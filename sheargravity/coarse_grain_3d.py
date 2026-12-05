import numpy as np
import matplotlib.pyplot as plt
import os
from numpy import pi, exp, cos, sin
from scipy.spatial.distance import cdist

def main():
    print('Beginning Coarse Graining')
    
    for flagg in range(1, 2):  # MATLAB: for flagg=1:1
        
        # Parameters
        Nfile = 500  # File averaging number
        startfile = 52000000  # Start file timestep
        fileinc = 40000  # File timestep increment
        dl = 0.0008  # Size of larger grains
        ds = 0.0008  # Size of smaller grains
        err = 0.2  # Grain size fluctuation
        dllower = dl * (1 - err)  # Lower bound of larger grain size
        dlupper = dl * (1 + err)  # Upper bound of larger grain size
        dslower = ds * (1 - err)  # Lower bound of smaller grain size
        dsupper = ds * (1 + err)  # Upper bound of smaller grain size
        init_cl = 0.5  # Initial cl
        init_cs = 1 - init_cl
        d = init_cl * dl + init_cs * ds  # Averaged grain size
        exclude_top = 4 * d  # Exclude grains within such wall distance
        exclude_bottom = 4 * d
        binsize = 4.0 * d  # Thickness of each bin, relative to the larger grain size
        Nslice = 600  # Slice distance is approximately 0.6d now
        vol_bin = binsize * 20 * d * 10 * d
        
        # Initialize arrays
        Vx = np.zeros((Nfile, Nslice))
        Vy = np.zeros((Nfile, Nslice))
        Vz = np.zeros((Nfile, Nslice))
        Vx_grad = np.zeros((Nfile, Nslice))
        Vx_grad_grad = np.zeros((Nfile, Nslice))
        
        dfield = np.zeros((Nfile, Nslice))
        
        phi = np.zeros((Nfile, Nslice))
        cl = np.zeros((Nfile, Nslice))
        cl_grad = np.zeros((Nfile, Nslice))
        
        pressure = np.zeros((Nfile, Nslice))
        pressure_grad = np.zeros((Nfile, Nslice))
        
        # Stresses
        Sigma_xx = np.zeros((Nfile, Nslice))
        Sigma_yy = np.zeros((Nfile, Nslice))
        Sigma_zz = np.zeros((Nfile, Nslice))
        Sigma_xy = np.zeros((Nfile, Nslice))
        Sigma_xz = np.zeros((Nfile, Nslice))
        Sigma_yz = np.zeros((Nfile, Nslice))
        
        z_slice = np.zeros((Nfile, Nslice))
        z_spatial = np.zeros((Nfile, Nslice))
        
        # Coarse graining setup (moved outside loop)
        W = 4 * d
        n = 10
        m = 2 * n + 1
        
        # Pre-calculate weighting functions
        c = W / 2
        dummy = np.linspace(-c, c, m)
        
        # Lucy function
        lucy_fun = -3 * np.abs(dummy / c)**4 + 8 * np.abs(dummy / c)**3 - 6 * np.abs(dummy / c)**2 + 1
        norm = np.sum(np.abs(lucy_fun))
        lucy_fun = lucy_fun / norm
        
        # Lucy function gradient
        lucy_fun_grad_left = (1/norm) * (12/c * np.abs(dummy[:n]/c)**3 - 24/c * np.abs(dummy[:n]/c)**2 + 12/c * np.abs(dummy[:n]/c))
        lucy_fun_grad_right = (1/norm) * (-12/c * np.abs(dummy[n+1:2*n+1]/c)**3 + 24/c * np.abs(dummy[n+1:2*n+1]/c)**2 - 12/c * np.abs(dummy[n+1:2*n+1]/c))
        lucy_fun_grad = -np.concatenate([lucy_fun_grad_left, [0], lucy_fun_grad_right])
        
        # Lucy function second gradient
        lucy_fun_grad_grad_left = (1/norm) * (36/c**2 * np.abs(dummy[:n]/c)**2 - 48/c**2 * np.abs(dummy[:n]/c) + 12/c**2)
        lucy_fun_grad_grad_right = -(1/norm) * (-36/c**2 * np.abs(dummy[n+1:2*n+1]/c)**2 + 48/c**2 * np.abs(dummy[n+1:2*n+1]/c) - 12/c**2)
        lucy_fun_grad_grad = -np.concatenate([lucy_fun_grad_grad_left, [0], lucy_fun_grad_grad_right])
        
        # Gaussian Function
        sigma = W / 10
        dummy_gauss = np.linspace(-W/2, W/2, m)
        gauss_fun = np.exp(-dummy_gauss**2 / (2 * sigma**2))
        norm_gauss = np.sum(np.abs(gauss_fun))
        gauss_fun = gauss_fun / norm_gauss
        gauss_fun_grad = (1/norm_gauss/sigma**2) * np.exp(-dummy_gauss**2/(2*sigma**2)) * dummy_gauss
        gauss_fun_grad_grad = (1/norm_gauss/sigma**4) * np.exp(-dummy_gauss**2/(2*sigma**2)) * (dummy_gauss**2 - sigma**2)
        
        for filecount in range(1, Nfile + 1):
            currentfile = startfile + (filecount - 1) * fileinc
            textFileName = f'output-shear-{currentfile}.txt'
            
            if os.path.exists(textFileName):
                print(f'Reading data from file {filecount}')
                
                # Read data (skip first 9 lines)
                data = np.loadtxt(textFileName, skiprows=9)
                
                # Delete boundary grains (id==2)
                boundary_mask = data[:, 1] != 2
                data = data[boundary_mask]
                
                bottom = np.min(data[:, 4]) + exclude_bottom
                top = np.max(data[:, 4]) - exclude_top
                z_slice_inst = np.linspace(top, bottom, Nslice)
                
                Natoms = data.shape[0]
                
                # Extract relevant columns for vectorized operations
                z_coords = data[:, 4]
                diameters = data[:, 8]
                radii = diameters / 2
                grain_areas = (4/3) * pi * radii**3
                
                # Velocities
                vx_data = data[:, 5]
                vy_data = data[:, 6]
                vz_data = data[:, 7]
                
                # Stress data (fixed column indexing)
                stress_xx = data[:, 10]
                stress_yy = data[:, 11]
                stress_zz = data[:, 12]
                stress_xy = data[:, 13]
                stress_xz = data[:, 14]
                stress_yz = data[:, 15]
                
                # Pressure calculation
                pressure_data = -(stress_xx + stress_yy + stress_zz) / 3
                
                # Grain size classification
                large_grain_mask = (diameters > dllower) & (diameters < dlupper)
                small_grain_mask = (diameters > dslower) & (diameters < dsupper)
                
                # Initialize instantaneous arrays
                phi_inst = np.zeros(Nslice)
                cl_inst = np.zeros(Nslice)
                cl_grad_inst = np.zeros(Nslice)
                Vx_inst = np.zeros(Nslice)
                Vy_inst = np.zeros(Nslice)
                Vz_inst = np.zeros(Nslice)
                Vx_grad_inst = np.zeros(Nslice)
                Vx_grad_grad_inst = np.zeros(Nslice)
                dfield_inst = np.zeros(Nslice)
                
                pressure_inst = np.zeros(Nslice)
                pressure_grad_inst = np.zeros(Nslice)
                
                # Stresses
                Sigma_xx_inst = np.zeros(Nslice)
                Sigma_yy_inst = np.zeros(Nslice)
                Sigma_zz_inst = np.zeros(Nslice)
                Sigma_xy_inst = np.zeros(Nslice)
                Sigma_xz_inst = np.zeros(Nslice)
                Sigma_yz_inst = np.zeros(Nslice)
                
                # Vectorized computation for each slice
                for k in range(Nslice):
                    # Create sub-grid points
                    Zsub = np.linspace(z_slice_inst[k] - W/2, z_slice_inst[k] + W/2, m)
                    
                    # Calculate distances from all grains to all sub-grid points
                    z_coords_expanded = z_coords[:, np.newaxis]  # Shape: (Natoms, 1)
                    Zsub_expanded = Zsub[np.newaxis, :]  # Shape: (1, m)
                    h_matrix = np.abs(z_coords_expanded - Zsub_expanded)  # Shape: (Natoms, m)
                    
                    # Calculate intersections vectorized
                    radii_expanded = radii[:, np.newaxis]  # Shape: (Natoms, 1)
                    intersection_mask = h_matrix < (radii_expanded + binsize/2)
                    
                    # Initialize cross sections matrix
                    cross_sec_matrix = np.zeros((Natoms, m))
                    
                    # Calculate cross sections with fixed indexing
                    for i in range(Natoms):
                        for j in range(m):
                            if intersection_mask[i, j]:
                                h = h_matrix[i, j]
                                r = radii[i]
                                
                                # Case 1: Center of grain outside the bin
                                if h > binsize/2:
                                    arc_height = r + binsize/2 - h
                                    cross_sec_matrix[i, j] = pi/3 * arc_height**2 * (3*r - arc_height)
                                
                                # Case 2: Center of grain inside the bin but one segment is outside
                                elif h <= binsize/2 and h > (binsize/2 - r):
                                    arc_height = r + binsize/2 - h
                                    cross_sec_matrix[i, j] = pi/3 * arc_height**2 * (3*r - arc_height)
                                
                                # Case 3: Fully inside the bin
                                elif h <= (binsize/2 - r):
                                    cross_sec_matrix[i, j] = grain_areas[i]
                    
                    # Sum cross sections for each sub-grid point
                    cross_sec_inst = np.sum(cross_sec_matrix, axis=0)
                    
                    # Calculate cross sections for large and small grains
                    cross_sec_l = np.sum(cross_sec_matrix[large_grain_mask], axis=0)
                    cross_sec_s = np.sum(cross_sec_matrix[small_grain_mask], axis=0)
                    
                    # Weighted quantities
                    Vx_sub_inst = np.sum(cross_sec_matrix * vx_data[:, np.newaxis], axis=0)
                    Vy_sub_inst = np.sum(cross_sec_matrix * vy_data[:, np.newaxis], axis=0)
                    Vz_sub_inst = np.sum(cross_sec_matrix * vz_data[:, np.newaxis], axis=0)
                    
                    # Fixed pressure calculation
                    pressure_sub_inst = np.sum(cross_sec_matrix * pressure_data[:, np.newaxis] / grain_areas[:, np.newaxis], axis=0)
                    
                    # Stress components
                    Sigma_xx_sub_inst = np.sum(cross_sec_matrix * stress_xx[:, np.newaxis] / grain_areas[:, np.newaxis], axis=0)
                    Sigma_yy_sub_inst = np.sum(cross_sec_matrix * stress_yy[:, np.newaxis] / grain_areas[:, np.newaxis], axis=0)
                    Sigma_zz_sub_inst = np.sum(cross_sec_matrix * stress_zz[:, np.newaxis] / grain_areas[:, np.newaxis], axis=0)
                    Sigma_xy_sub_inst = np.sum(cross_sec_matrix * stress_xy[:, np.newaxis] / grain_areas[:, np.newaxis], axis=0)
                    Sigma_xz_sub_inst = np.sum(cross_sec_matrix * stress_xz[:, np.newaxis] / grain_areas[:, np.newaxis], axis=0)
                    Sigma_yz_sub_inst = np.sum(cross_sec_matrix * stress_yz[:, np.newaxis] / grain_areas[:, np.newaxis], axis=0)
                    
                    # Choose weighting function based on flagg
                    if abs(flagg - 1) < 1e-3:
                        wei_fun = lucy_fun
                        wei_fun_grad = -lucy_fun_grad
                        wei_fun_grad_grad = -lucy_fun_grad_grad
                    elif abs(flagg - 2) < 1e-3:
                        wei_fun = gauss_fun
                        wei_fun_grad = -gauss_fun_grad
                        wei_fun_grad_grad = -gauss_fun_grad_grad
                    
                    # Calculate weighted averages
                    phi_inst[k] = np.dot(wei_fun, cross_sec_inst / vol_bin)
                    
                    # Avoid division by zero
                    cross_sec_nonzero = np.where(cross_sec_inst != 0, cross_sec_inst, 1e-12)
                    cl_inst[k] = np.dot(wei_fun, cross_sec_l / cross_sec_nonzero)
                    cl_grad_inst[k] = np.dot(wei_fun_grad, cross_sec_l / cross_sec_nonzero)
                    
                    Vx_inst[k] = np.dot(wei_fun, Vx_sub_inst / cross_sec_nonzero)
                    Vy_inst[k] = np.dot(wei_fun, Vy_sub_inst / cross_sec_nonzero)
                    Vz_inst[k] = np.dot(wei_fun, Vz_sub_inst / cross_sec_nonzero)
                    Vx_grad_inst[k] = np.dot(wei_fun_grad, Vx_sub_inst / cross_sec_nonzero)
                    Vx_grad_grad_inst[k] = np.dot(wei_fun_grad_grad, Vx_sub_inst / cross_sec_nonzero)
                    
                    dfield_inst[k] = (1 - cl_inst[k]) * ds + cl_inst[k] * dl
                    
                    pressure_inst[k] = np.dot(wei_fun, pressure_sub_inst / vol_bin)
                    pressure_grad_inst[k] = np.dot(wei_fun_grad, pressure_sub_inst / vol_bin)
                    
                    # Stresses
                    Sigma_xx_inst[k] = np.dot(wei_fun, Sigma_xx_sub_inst / vol_bin)
                    Sigma_yy_inst[k] = np.dot(wei_fun, Sigma_yy_sub_inst / vol_bin)
                    Sigma_zz_inst[k] = np.dot(wei_fun, Sigma_zz_sub_inst / vol_bin)
                    Sigma_xy_inst[k] = np.dot(wei_fun, Sigma_xy_sub_inst / vol_bin)
                    Sigma_xz_inst[k] = np.dot(wei_fun, Sigma_xz_sub_inst / vol_bin)
                    Sigma_yz_inst[k] = np.dot(wei_fun, Sigma_yz_sub_inst / vol_bin)
                
                print(f"Processing data of file {filecount}")
                
                # Store results
                Vx[filecount-1, :] = Vx_inst
                Vy[filecount-1, :] = Vy_inst
                Vz[filecount-1, :] = Vz_inst
                Vx_grad[filecount-1, :] = Vx_grad_inst
                Vx_grad_grad[filecount-1, :] = Vx_grad_grad_inst
                
                phi[filecount-1, :] = phi_inst
                cl[filecount-1, :] = cl_inst
                cl_grad[filecount-1, :] = cl_grad_inst
                
                dfield[filecount-1, :] = dfield_inst
                
                pressure[filecount-1, :] = pressure_inst
                pressure_grad[filecount-1, :] = pressure_grad_inst
                
                # Stresses
                Sigma_xx[filecount-1, :] = Sigma_xx_inst
                Sigma_yy[filecount-1, :] = Sigma_yy_inst
                Sigma_zz[filecount-1, :] = Sigma_zz_inst
                Sigma_xy[filecount-1, :] = Sigma_xy_inst
                Sigma_xz[filecount-1, :] = Sigma_xz_inst
                Sigma_yz[filecount-1, :] = Sigma_yz_inst
                
                z_slice[filecount-1, :] = z_slice_inst
                z_spatial[filecount-1, :] = z_slice_inst[0] - z_slice_inst + exclude_top
                
            else:
                print(f'File {textFileName} does not exist.')
        
        # Calculate averages
        phi_avg = np.mean(phi, axis=0)
        cl_avg = np.mean(cl, axis=0)
        cl_grad_avg = np.mean(cl_grad, axis=0)
        dfield_avg = np.mean(dfield, axis=0)
        
        Vx_avg = np.mean(Vx, axis=0)
        Vy_avg = np.mean(Vy, axis=0)
        Vz_avg = np.mean(Vz, axis=0)
        Vx_grad_avg = np.mean(Vx_grad, axis=0)
        Vx_grad_grad_avg = np.mean(Vx_grad_grad, axis=0)
        
        pressure_avg = np.mean(pressure, axis=0)
        pressure_grad_avg = np.mean(pressure_grad, axis=0)
        
        # Stresses
        Sigma_xx_avg = np.mean(Sigma_xx, axis=0)
        Sigma_yy_avg = np.mean(Sigma_yy, axis=0)
        Sigma_zz_avg = np.mean(Sigma_zz, axis=0)
        Sigma_xy_avg = np.mean(Sigma_xy, axis=0)
        Sigma_xz_avg = np.mean(Sigma_xz, axis=0)
        Sigma_yz_avg = np.mean(Sigma_yz, axis=0)
        
        z_avgg = np.mean(z_slice, axis=0)
        z_avg = z_avgg[0] - z_avgg
        z_norm = np.mean(z_spatial, axis=0) / d
        mu = np.abs(Sigma_xy_avg) / np.where(pressure_avg == 0, 1e-12, pressure_avg)
        
        # Original 4 plots
        fig1 = plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 2, 1)
        plt.plot(z_norm, Vx_avg, '--r', linewidth=2, label='Lucy' if flagg == 1 else 'Gauss')
        plt.xlabel('x (m)', fontsize=20)
        plt.ylabel('Vx (m/s)', fontsize=20)
        plt.tick_params(labelsize=16)
        if flagg == 2:
            plt.legend(fontsize=16)
        
        plt.subplot(2, 2, 2)
        plt.plot(z_norm, phi_avg, '--r', linewidth=2, label='Lucy' if flagg == 1 else 'Gauss')
        plt.xlabel('x (m)', fontsize=20)
        plt.ylabel(r'$\phi_{avg}$', fontsize=20)
        plt.tick_params(labelsize=16)
        if flagg == 2:
            plt.legend(fontsize=16)
        
        plt.subplot(2, 2, 3)
        plt.plot(z_norm, cl_avg, '--r', linewidth=2, label='Lucy' if flagg == 1 else 'Gauss')
        plt.xlabel('x (m)', fontsize=20)
        plt.ylabel(r'$C_l$', fontsize=20)
        plt.tick_params(labelsize=16)
        if flagg == 2:
            plt.legend(fontsize=16)
        
        plt.subplot(2, 2, 4)
        plt.plot(z_norm, mu, '--r', linewidth=2, label='Lucy' if flagg == 1 else 'Gauss')
        plt.xlabel('x (m)', fontsize=20)
        plt.ylabel(r'$\mu$', fontsize=20)
        plt.tick_params(labelsize=16)
        if flagg == 2:
            plt.legend(fontsize=16)
        
        plt.tight_layout()
        fig1.savefig('original_figures.png', dpi=300, bbox_inches='tight')
        #plt.show()
        
        # Additional plots for stress components
        fig2 = plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 3, 1)
        plt.plot(z_norm, Sigma_xx_avg, '--b', linewidth=2)
        plt.xlabel('x (m)', fontsize=14)
        plt.ylabel(r'$\sigma_{xx}$', fontsize=14)
        plt.tick_params(labelsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 3, 2)
        plt.plot(z_norm, Sigma_yy_avg, '--g', linewidth=2)
        plt.xlabel('x (m)', fontsize=14)
        plt.ylabel(r'$\sigma_{yy}$', fontsize=14)
        plt.tick_params(labelsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 3, 3)
        plt.plot(z_norm, Sigma_zz_avg, '--r', linewidth=2)
        plt.xlabel('x (m)', fontsize=14)
        plt.ylabel(r'$\sigma_{zz}$', fontsize=14)
        plt.tick_params(labelsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 3, 4)
        plt.plot(z_norm, Sigma_xy_avg, '--c', linewidth=2)
        plt.xlabel('x (m)', fontsize=14)
        plt.ylabel(r'$\sigma_{xy}$', fontsize=14)
        plt.tick_params(labelsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 3, 5)
        plt.plot(z_norm, Sigma_xz_avg, '--m', linewidth=2)
        plt.xlabel('x (m)', fontsize=14)
        plt.ylabel(r'$\sigma_{xz}$', fontsize=14)
        plt.tick_params(labelsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 3, 6)
        plt.plot(z_norm, Sigma_yz_avg, '--k', linewidth=2)
        plt.xlabel('x (m)', fontsize=14)
        plt.ylabel(r'$\sigma_{yz}$', fontsize=14)
        plt.tick_params(labelsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.suptitle('Stress Components', fontsize=16)
        plt.tight_layout()
        fig2.savefig('stress_components.png', dpi=300, bbox_inches='tight')
        #plt.show()
        
        # Velocity components plot
        fig3 = plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.plot(z_norm, Vx_avg, '--r', linewidth=2)
        plt.xlabel('x (m)', fontsize=14)
        plt.ylabel(r'$V_x$ (m/s)', fontsize=14)
        plt.tick_params(labelsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 2)
        plt.plot(z_norm, Vy_avg, '--g', linewidth=2)
        plt.xlabel('x (m)', fontsize=14)
        plt.ylabel(r'$V_y$ (m/s)', fontsize=14)
        plt.tick_params(labelsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 3)
        plt.plot(z_norm, Vz_avg, '--b', linewidth=2)
        plt.xlabel('x (m)', fontsize=14)
        plt.ylabel(r'$V_z$ (m/s)', fontsize=14)
        plt.tick_params(labelsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.suptitle('Velocity Components', fontsize=16)
        plt.tight_layout()
        fig3.savefig('velocity_components.png', dpi=300, bbox_inches='tight')
        #plt.show()
        
        print("Analysis complete. Plots saved as:")
        # phi_avg cl_avg mu Sigma_xx_avg Sigma_yy_avg Sigma_zz_avg 
        # Sigma_xy_avg Sigma_xz_avg Sigma_yz_avg Vx_avg Vy_avg Vz_avg
        with open("dem-output.txt", "w") as f:
            f.write(f"{phi_avg}\n")
            f.write(f"{cl_avg}\n")
            f.write(f"{mu}\n")
            f.write(f"{Sigma_xx_avg}\n")
            f.write(f"{Sigma_yy_avg}\n")
            f.write(f"{Sigma_zz_avg}\n")
            f.write(f"{Sigma_xy_avg}\n")
            f.write(f"{Sigma_xz_avg}\n")
            f.write(f"{Sigma_yz_avg}\n")
            f.write(f"{Vx_avg}\n")
            f.write(f"{Vy_avg}\n")
            f.write(f"{Vz_avg}\n")
            f.write(f"{z_norm}\n")

if __name__ == "__main__":
    main()