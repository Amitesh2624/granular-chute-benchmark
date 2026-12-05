clear
clc

for flagg=1:1

Nfile = 1000; % File averaging number
startfile = 52000000; % Start file timestep
fileinc = 20000; % File timestep increment
dl = 0.0008; % Size of larger grains
ds = 0.0008; % Size of smaller grains
err = 0.2; % Grain size fluctuation
dllower = dl*(1-err); % Lower bound of larger grain size
dlupper = dl*(1+err); % Upper bound of larger grain size
dslower = ds*(1-err); % Lower bound of smaller grain size
dsupper = ds*(1+err); % Upper bound of smaller grain size
init_cl = 0.5; % Initial cl
init_cs = 1 - init_cl;
d = init_cl*dl + init_cs*ds; % Averaged grain size
exclude_top = 4*d; % Exclude grains within such wall distance
exclude_bottom = 4*d;
binsize = 4.0*d; % Thickness of each bin, relative to the larger grain size
Nslice = 600; % Slice distance is approximately 0.6d now
vol_bin = binsize*20*d*10*d;
%Vxl = zeros(Nfile,Nslice); % Final Vx of each slice
%Vxs = zeros(Nfile,Nslice);

Vx = zeros(Nfile,Nslice);
Vx_grad = zeros(Nfile,Nslice);
Vx_grad_grad = zeros(Nfile,Nslice);

dfield = zeros(Nfile,Nslice);

phi = zeros(Nfile,Nslice);
cl  = zeros(Nfile,Nslice);
cl_grad = zeros(Nfile,Nslice);

pressure = zeros(Nfile,Nslice);
pressure_grad = zeros(Nfile,Nslice);

%%stresses%%%
Sigma_xx = zeros(Nfile,Nslice);
Sigma_yy = zeros(Nfile,Nslice);
Sigma_zz = zeros(Nfile,Nslice);
Sigma_xy = zeros(Nfile,Nslice);
Sigma_xz = zeros(Nfile,Nslice);
Sigma_yz = zeros(Nfile,Nslice);
%%%%%%%%%%%%%

z_slice = zeros(Nfile,Nslice);
z_spatial = zeros(Nfile,Nslice);
for filecount = 1:Nfile
 
  currentfile = startfile + (filecount-1)*fileinc;
    textFileName = ['output-shear-' num2str(currentfile) '.txt'];
	if exist(textFileName, 'file')
        data = dlmread(textFileName,' ',9,0);
        
        % Delete boundary grains
        Natoms = size(data,1); % Total line number
        boundary = zeros(Natoms,1);
        boundary_count = 1;
        for line=1:Natoms
            id = data(line,2);
            if (id==2)
                boundary(boundary_count) = line;
                boundary_count = boundary_count+1;
            end
        end
        boundary(boundary_count:end) = [];
        data(boundary,:) = [];
      
        bottom = min(data(:,5)) + exclude_bottom;
        top = max(data(:,5)) - exclude_top;
        Delta = (top-bottom)/(Nslice-1); % Distance between two slices.
        z_slice_inst =top:-Delta:bottom; % Coords of all slices.
        
        Natoms = size(data,1); % Total grain number
                 
    %%%%%%%%%%Coarse_graining variable%%%%%%%%%%%%%%%%%
         W=4*d;n=10;m=2*n+1;
     
         del =W/(2*n);
         
       %%%%%%% %%%%%weighting function%%%%%%%%%%%%%%%%%%%
   % dummy=1:m;
    
    c=W/2;dummy = -c:del:c;
    lucy_fun = 1*(-3*abs(dummy/c).^4 + 8*abs(dummy/c).^3 -6*abs(dummy/c).^2 +1);
    norm = sum(abs(lucy_fun));
    lucy_fun = lucy_fun/norm;
    lucy_fun_grad = 1/norm*(+12/c*abs(dummy(1:n)/c).^3 - 24/c*abs(dummy(1:n)/c).^2 + 12/c*abs(dummy(1:n)/c).^1 );
    lucy_fun_grad = -[lucy_fun_grad, 1/norm*(-12/c*abs(dummy(n+1:2*n+1)/c).^3 + 24/c*abs(dummy(n+1:2*n+1)/c).^2 - 12/c*abs(dummy(n+1:2*n+1)/c).^1 )];
    
    lucy_fun_grad_grad = 1/norm*(+36/c^2 *abs(dummy(1:n)/c).^2 - 48/c^2*abs((dummy(1:n)/c)) + 12/c^2);
    
    lucy_fun_grad_grad = -[lucy_fun_grad_grad, -1/norm*(-36/c^2 *abs(dummy(n+1:2*n+1)/c).^2 + 48/c^2*abs((dummy(n+1:2*n+1)/c)) - 12/c^2)];
    
%     %%%%%%%%%%%Gaussian Function%%%%%%%%%%%%%%%%%%%%
    sigma=W/10; dummy = -W/2:del:W/2;
    gauss_fun = exp(-dummy.^2/2/sigma^2);
    norm = sum(abs(gauss_fun));
    gauss_fun = 1/norm*(gauss_fun);
    gauss_fun_grad = 1/norm/sigma^2* exp(-dummy.^2/2/sigma^2).*dummy;
    
    gauss_fun_grad_grad = 1/norm/sigma^4 *exp(-dummy.^2/2/sigma^2).*(dummy.^2 - sigma^2);
%     
%     %-1/119.9520/10
%     %wei_fun2=1;
%     %%%%%%%%%Cosine function%%%%%%%%%%%%%%%%%%%%%%%%%
%     dummy = -W/2:del:W/2;
%     cos_fun = cos(pi/W.*dummy);
%     norm = sum(abs(cos_fun));
%     cos_fun = 1/norm*cos_fun;
%     cos_fun_grad = 1/norm*pi/W *sin(pi/W.*dummy);
%     cos_fun_grad_grad = - 1/norm * (pi/W)^2*cos(pi/W.*dummy); 
    
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%/4.0016*(-12/c*abs(dummy(n+1:2*n+1)/c).^3 + 24/c*abs(dummy(n+1:2*n+1)/c).^2 - 12/c*abs(dummy(n+1:2*n+1)/c).^1 )];
        phi_inst = zeros(Nslice,1);
        cl_inst =zeros(Nslice,1);
        cl_grad_inst = zeros(Nslice,1);
      	Vx_inst = zeros(Nslice,1);	
		Vx_grad_inst = zeros(Nslice,1);
        Vx_grad_grad_inst = zeros(Nslice,1);
        dfield_inst = zeros(Nslice,1);
      
        pressure_inst = zeros(Nslice,1);
        pressure_grad_inst = zeros(Nslice,1);
        
        %%%%sresses%%%%%%
        Sigma_xx_inst = zeros(Nslice,1);
        Sigma_yy_inst = zeros(Nslice,1);
        Sigma_zz_inst = zeros(Nslice,1);
        Sigma_xy_inst = zeros(Nslice,1);
        Sigma_xz_inst = zeros(Nslice,1); 
        Sigma_yz_inst = zeros(Nslice,1);
        %%%%%%%%%%%%%%%%%
        
   for k=1:Nslice
       
       cross_sec_inst=zeros(m,1);
       cross_sec_l = zeros(m,1);
	   cross_sec_s = zeros(m,1);	
       
       Vx_sub_inst = zeros(m,1);
       pressure_sub_inst = zeros(m,1);
       
       %%%%stresses%%%%%%%
       Sigma_xx_sub_inst = zeros(m,1);
       Sigma_yy_sub_inst = zeros(m,1);
       Sigma_zz_sub_inst = zeros(m,1);
       Sigma_xy_sub_inst = zeros(m,1);
       Sigma_xz_sub_inst = zeros(m,1);
       Sigma_yz_sub_inst = zeros(m,1);
       %%%%%%%%%%%%%%%%%%%
	
	
       Zsub =z_slice_inst(k)-W/2 :del: z_slice_inst(k)+W/2;
     for m=1:2*n+1
       for line=1:Natoms
           
           
           Zcoord = data(line,5);
           diam = data(line,12);
           radius = diam/2;
           grain_area = 4/3 *pi*radius*radius*radius;
           h=abs(Zcoord-Zsub(m));
            
%            if h < radius
%                %%%%%%%%%%%%%%3D%%%%%%%%%%%%%%%%%
%         %       cross_sec = pi*(radius*radius - h*h);
%                %%%%%%%%%%%%%%2D%%%%%%%%%%%%%%%%%
% 			   cross_sec = 2*sqrt(radius*radius-h*h);
% 			   
% 			   cross_sec_inst(m) = cross_sec_inst(m) + cross_sec; 
% 			   %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 			  % cross_sec_l(m) = cross_sec_l(m) + cross_sec;
% 			  % cross_sec_s(m) = cross_sec_s(m) + cross_sec;
%                            
% 			   %%%%%%%%%added%%%
% 			   if (diam > dllower) && (diam < dlupper)
%                         cross_sec_l(m) = cross_sec_l(m) + cross_sec;
%                        % Vxl_sub_inst(m) = Vxl_sub_inst(m) + cross_sec*data(line,6);
%                         % This elseif is actually unneccesary
%                     elseif (diam > dslower) && (diam < dsupper)
%                         cross_sec_s(m) = cross_sec_s(m) + cross_sec;
%                        % Vxs_sub_inst(m) = Vxs_sub_inst(m) + cross_sec*data(line,6);
%                     else
%                         fprintf('Wrong grain size.\n');
%                end
			   %%%%%%%%%%%%%%%%%
               if h < (radius + binsize/2) % This grain intercept a bin
                   if h > binsize/2 % Center of grain outside the bin
                        arc_height = (radius + binsize/2 - h);
                        %cross_sec = radius*radius*acos((radius-arc_height)/radius) - (radius - arc_height)*sqrt(2*radius*arc_height - arc_height*arc_height);
                        cross_sec = pi/3*arc_height^2*(3*radius - arc_height);
                    elseif h > (binsize/2 - radius) % Center of grain inside the bin but one segment is outside
                        arc_height = (radius + binsize/2 - h);
                        %cross_sec = radius*radius*pi - radius*radius*acos((radius-arc_height)/radius) + (radius - arc_height)*sqrt(2*radius*arc_height - arc_height*arc_height);
                        cross_sec = pi/3*arc_height^2*(3*radius - arc_height);
                    else % Fully inside the bin
                        cross_sec = grain_area;
                    end
                    
                    cross_sec_inst(m) = cross_sec_inst(m) + cross_sec; % Add on to total cross section of this slice
                    Vx_sub_inst(m) = Vx_sub_inst(m) + cross_sec*data(line,6);
                    pressure_sub_inst(m) = pressure_sub_inst(m) - cross_sec*(data(line,11)+data(line,12)+data(line,13))/3/grain_area;
                    
                    %%%%stresses%%%%%%
                   Sigma_xx_sub_inst(m) = Sigma_xx_sub_inst(m) + cross_sec*data(line,11)/grain_area;
                   Sigma_yy_sub_inst(m) = Sigma_yy_sub_inst(m) + cross_sec*data(line,12)/grain_area;
                   Sigma_zz_sub_inst(m) = Sigma_zz_sub_inst(m) + cross_sec*data(line,13)/grain_area;
               
                   Sigma_xy_sub_inst(m) = Sigma_xy_sub_inst(m) + cross_sec*data(line,14)/grain_area;
                   Sigma_xz_sub_inst(m) = Sigma_xz_sub_inst(m) + cross_sec*data(line,15)/grain_area;
                   Sigma_yz_sub_inst(m) = Sigma_yz_sub_inst(m) + cross_sec*data(line,16)/grain_area; 
                    %%%%%%%%%%%%%%%%%%
                   
                    if (diam > dllower) && (diam < dlupper)
                        cross_sec_l(m) = cross_sec_l(m) + cross_sec;
                       % Vxl_inst(slice) = Vxl_inst(slice) + cross_sec*data(line,6);
                        % This elseif is actually unneccesary
                    elseif (diam > dslower) && (diam < dsupper)
                        cross_sec_s(m) = cross_sec_s(m) + cross_sec;
                       % Vxs_inst(slice) = Vxs_inst(slice) + cross_sec*data(line,6);
                    else
                        fprintf('Wrong grain size.\n');
                    end
                end
               %%%%%%%%%%%%%%%%%%%%%%%%
			   
			   
          
           %end
           
       end
     end
     
 if (abs(flagg-1)<1e-3)   
    %%%%%%%%%%%Lucy fun%%%%%%%%%%%%%     
    wei_fun = lucy_fun;
    wei_fun_grad = -lucy_fun_grad;
    wei_fun_grad_grad = -lucy_fun_grad_grad;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%     
 elseif(abs(flagg-2)<1e-3)    
%%%%%%%%%%%Gauss fun%%%%%%%%%%%%%     
   wei_fun = gauss_fun;
   wei_fun_grad = -gauss_fun_grad;
   wei_fun_grad_grad = -gauss_fun_grad_grad;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
 end
%%%%%%%%%%%Cosine fun%%%%%%%%%%%%%     
%    wei_fun = cos_fun;
%    wei_fun_grad = cos_fun_grad;
%    wei_fun_grad_grad = cos_fun_grad_grad;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
         %%  vol_frac_inst(k) =wei_fun * (cross_sec_inst./area);
%'ff'
           phi_inst(k) = wei_fun * (cross_sec_inst./vol_bin);
           cl_inst(k) = wei_fun * (cross_sec_l./cross_sec_inst);
           
           cl_grad_inst(k) = wei_fun_grad * (cross_sec_l./cross_sec_inst);
           
		  % Vxs_inst(k) = wei_fun * ( Vxs_sub_inst./cross_sec_s);

          % Vxl_inst(k) = wei_fun * ( Vxl_sub_inst./cross_sec_l);		   
		   
		    Vx_inst(k) = wei_fun * (Vx_sub_inst./cross_sec_inst);
           
            Vx_grad_inst(k) = wei_fun_grad * (Vx_sub_inst./cross_sec_inst);
            
            Vx_grad_grad_inst(k) = wei_fun_grad_grad * (Vx_sub_inst./cross_sec_inst);
            
            dfield_inst(k) = (1-cl_inst(k))*ds + cl_inst(k)*dl;
            
            pressure_inst(k) = wei_fun * (pressure_sub_inst./vol_bin);
            
            pressure_grad_inst(k) = wei_fun_grad * (pressure_sub_inst./vol_bin);
            
            %%%%stresses%%%%%%
             Sigma_xx_inst(k) = wei_fun * (Sigma_xx_sub_inst./vol_bin);
             Sigma_yy_inst(k) = wei_fun * (Sigma_yy_sub_inst./vol_bin);
             Sigma_zz_inst(k) = wei_fun * (Sigma_zz_sub_inst./vol_bin);
             
             Sigma_xy_inst(k) = wei_fun * (Sigma_xy_sub_inst./vol_bin);
             Sigma_xz_inst(k) = wei_fun * (Sigma_xz_sub_inst./vol_bin);
             Sigma_yz_inst(k) = wei_fun * (Sigma_yz_sub_inst./vol_bin);
            %%%%%%%%%%%%%%%%%%
     
   end
   
   filecount

        Vx(filecount,:) = Vx_inst';
        Vx_grad(filecount,:) = Vx_grad_inst';
        Vx_grad_grad(filecount,:) = Vx_grad_grad_inst';

        phi(filecount,:) = phi_inst';
        cl(filecount,:) = cl_inst';
        cl_grad(filecount, :) = cl_grad_inst';
        
        dfield(filecount,:) = dfield_inst';
        
        pressure(filecount,:) = pressure_inst';
        pressure_grad(filecount,:) = pressure_grad_inst';
        
        %%%%%stresses%%%%%%%%%
        Sigma_xx(filecount,:) = Sigma_xx_inst';
        Sigma_yy(filecount,:) = Sigma_yy_inst';
        Sigma_zz(filecount,:) = Sigma_zz_inst';

        Sigma_xy(filecount,:) = Sigma_xy_inst';
        Sigma_xz(filecount,:) = Sigma_xz_inst';
        Sigma_yz(filecount,:) = Sigma_yz_inst';
        %%%%%%%%%%%%%%%%%%%%%%%
        
        z_slice(filecount,:) = z_slice_inst';
        
        z_spatial(filecount,:) = z_slice_inst(1) - z_slice_inst' + exclude_top;
    else
		fprintf('File %s does not exist.\n', textFileName);
    
    end 

end

%Vx = cl.*Vxl + (1-cl).*Vxs;

%Vx_avg = mean(Vx,1); 
phi_avg = mean(phi,1);
cl_avg = mean(cl,1);
cl_grad_avg = mean(cl_grad,1);
dfield_avg = mean(dfield,1);

Vx_avg = mean(Vx,1);
Vx_grad_avg = mean(Vx_grad,1);
Vx_grad_grad_avg = mean(Vx_grad_grad,1);

pressure_avg = mean(pressure,1);
pressure_grad_avg = mean(pressure_grad,1);

%%%stresses%%%%%%
 Sigma_xx_avg = mean(Sigma_xx,1);
 Sigma_yy_avg = mean(Sigma_yy,1);
 Sigma_zz_avg = mean(Sigma_zz,1);
 
 Sigma_xy_avg = mean(Sigma_xy,1);
 Sigma_xz_avg = mean(Sigma_xz,1);
 Sigma_yz_avg = mean(Sigma_yz,1);
%%%%%%%%%%%%%%%%%

z_avgg = mean(z_slice,1); 
z_avg = z_avgg(1)-z_avgg;
z_norm =mean(z_spatial,1)./d;


% %%%%%calculating mu%%%%%%%%%%%%%
% cauchy_stress = zeros(3,3,Nslice); mu =zeros(1,Nslice); P=100;
% 
%  for i=1:Nslice
%  cauchy_stress(:,:,i) = [(Sigma_xx_avg(i)), (Sigma_xy_avg(i)), (Sigma_xz_avg(i)); (Sigma_xy_avg(i)), (Sigma_yy_avg(i)), (Sigma_yz_avg(i)); (Sigma_xz_avg(i)), (Sigma_yz_avg(i)), (Sigma_zz_avg(i))]; 
% 
% 
% 
%      sig_0 = cauchy_stress(:,:,i)- 1/3*(cauchy_stress(1,1,i)+cauchy_stress(2,2,i)+cauchy_stress(3,3,i))*eye(3);
% 
%      temp = sig_0.^2;
% 
%      mu(i) = sqrt(0.5*sum(temp(:)))./pressure_avg(i);
% 
%  end
% 
%  cauchy_stress_mean = [mean(Sigma_xx_avg), mean(Sigma_xy_avg), mean(Sigma_xz_avg); mean(Sigma_xy_avg),mean(Sigma_yy_avg), mean(Sigma_yz_avg); mean(Sigma_xz_avg),mean(Sigma_yz_avg),mean(Sigma_zz_avg)]; 
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% if (abs(flagg-1)<1e-3)
% %%%%%%  writing fields using lucy kernel %%%%%%%%%%%%%%
% dlmwrite('dia_lucy.txt',dfield);
% dlmwrite('phi_lucy.txt', phi);
% dlmwrite('cl_lucy.txt',cl);
% dlmwrite('cl_grad_lucy.txt',cl_grad);
% dlmwrite('Vx_lucy.txt',Vx);
% dlmwrite('Vx_grad_lucy.txt',Vx_grad);
% dlmwrite('Vx_grad_grad_lucy.txt',Vx_grad_grad);
% dlmwrite('Sigma_zz_lucy.txt', Sigma_zz);
% dlmwrite('Sigma_yy_lucy.txt', Sigma_yy);
% dlmwrite('Sigma_xx_lucy.txt', Sigma_xx);
% dlmwrite('Sigma_xy_lucy.txt', Sigma_xy);
% dlmwrite('Sigma_yz_lucy.txt', Sigma_yz);
% dlmwrite('Sigma_xz_lucy.txt', Sigma_xz);
% dlmwrite('pressure_lucy.txt',pressure);
% dlmwrite('pressure_grad_lucy.txt',pressure_grad);
% dlmwrite('mu_lucy.txt', mu);
% dlmwrite('z_norm.txt',z_norm);
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% elseif(abs(flagg-2)<1e-3)
% %%%%%%  writing fields using gauss kernel %%%%%%%%%%%%%%
% dlmwrite('dia_gauss.txt',dfield);
% dlmwrite('phi_gauss.txt', phi);
% dlmwrite('cl_gauss.txt',cl);
% dlmwrite('cl_grad_gauss.txt',cl_grad);
% dlmwrite('Vx_gauss.txt',Vx);
% dlmwrite('Vx_grad_gauss.txt',Vx_grad);
% dlmwrite('Vx_grad_grad_gauss.txt',Vx_grad_grad);
% dlmwrite('Sigma_zz_gauss.txt', Sigma_zz);
% dlmwrite('Sigma_yy_gauss.txt', Sigma_yy);
% dlmwrite('Sigma_xx_gauss.txt', Sigma_xx);
% dlmwrite('Sigma_xy_gauss.txt', Sigma_xy);
% dlmwrite('Sigma_yz_gauss.txt', Sigma_yz);
% dlmwrite('Sigma_xz_gauss.txt', Sigma_xz);
% dlmwrite('pressure_gauss.txt',pressure_avg);
% dlmwrite('pressure_grad_gauss.txt',pressure_grad);
% dlmwrite('mu_gauss.txt', mu);
% dlmwrite('z_norm.txt',z_norm);
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%  end




%%%%%%%%%%% extracting segregation and diffusion fluxes %%%%%%%%%%%%%%%%
% G = 9.8;theta=20;C_s = 0.23; C_diff = 0.20;
 %rhos = 2/3*0.002*2450;
 
 %w_p = C_diff*dfield_avg.^2.*abs(Vx_grad_avg).*cl_grad_avg - C_s*cl_avg.*(1-cl_avg).*dfield_avg.^2.*Vx_grad_grad_avg;
 
% x_scale = abs(dfield_avg.^2.*Vx_grad_avg./pressure_avg.*abs(pressure_grad_avg));
 
% w_p = abs(w_p./x_scale);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%dlmwrite('yslice',z_norm);
%dlmwrite('cl_smooth_filter.txt',cl);

 
 
 %pressure_avg =phi_avg.*rhos.*G.*z_avg.*cosd(theta);
 %dPdz =phi_avg.*rhos.*G.*cosd(theta);

%pressure_grad_avg=23.8766;
% xx = (dfield_avg).^2.*abs(Vx_grad_avg).*(cl_avg).*((1-cl_avg)).*pressure_grad_avg./pressure_avg;
% yy= C_s.*(dfield_avg).^2.*(cl_avg).*((1-cl_avg)).*abs((Vx_grad_grad_avg)) - C_diff.*(dfield_avg).^2.*abs(Vx_grad_avg).*(cl_grad_avg);
% 
 %yyy= C_s.*(dfield_avg).^2.*(cl_avg).*((1-cl_avg)).*abs((Vx_grad_grad_avg)) + C_diff.*(dfield_avg).^2.*abs(Vx_grad_avg).*(cl_grad_avg);
% %dlmwrite('scatter.txt', [xx,yy], 'precision',5);
    figure(11)
   if (abs(flagg-1)<1e-3)
    subplot(2,2,1)
    hold on
    plot(z_norm, Vx_avg,'--r')
    set(gca,'FontSize',30)
    xlabel('x (m)','FontSize',30,'Interpreter','latex')
    ylabel('Vx (m/s)','FontSize',30,'Interpreter','latex')
        
    subplot(2,2,2)
    hold on
    plot(z_norm, phi_avg,'--r')
    set(gca,'FontSize',30)
    xlabel('x (m)','FontSize',30,'Interpreter','latex')
    ylabel('$phi_avg$','FontSize',30,'Interpreter','latex')
%     
    subplot(2,2,3)
    hold on
    plot(z_norm, cl_avg,'--r')
    set(gca,'FontSize',30)
    xlabel('x (m)','FontSize',30,'Interpreter','latex')
    ylabel('$Cl$','FontSize',30,'Interpreter','latex')
    
    subplot(2,2,4)
    hold on
    plot(z_norm, mu,'--r')
    set(gca,'FontSize',30)
    xlabel('x (m)','FontSize',30,'Interpreter','latex')
    ylabel('$\mu$','FontSize',30,'Interpreter','latex')
    
  elseif(abs(flagg-2)<1e-3)
   
    subplot(2,2,1)
   % hold on
    plot(z_norm, Vx_avg,'--r')
    set(gca,'FontSize',30)
    xlabel('x (m)','FontSize',30,'Interpreter','latex')
    ylabel('Vx (m/s)','FontSize',30,'Interpreter','latex')
    leg = legend('Lucy','Gauss','Location','southwest');
    set(leg,'Interpreter','latex','FontSize',30);    
    
    subplot(2,2,2)
   % hold on
    plot(z_norm, phi_avg,'--r')
    set(gca,'FontSize',30)
    xlabel('x (m)','FontSize',30,'Interpreter','latex')
    ylabel('$phi_avg$','FontSize',30,'Interpreter','latex')
    leg = legend('Lucy','Gauss','Location','southwest');
    set(leg,'Interpreter','latex','FontSize',30);
    
    subplot(2,2,3)
  % hold on
    plot(z_norm, cl_avg,'--r')
    set(gca,'FontSize',30)
    xlabel('x (m)','FontSize',30,'Interpreter','latex')
    ylabel('$Cl$','FontSize',30,'Interpreter','latex')
    leg = legend('Lucy','Gauss','Location','southwest');
    set(leg,'Interpreter','latex','FontSize',30);
  
    
    subplot(2,2,4)
  %  hold on
    plot(z_norm, mu,'--r')
    set(gca,'FontSize',30)
    xlabel('x (m)','FontSize',30,'Interpreter','latex')
    ylabel('$\mu$','FontSize',30,'Interpreter','latex')
    leg = legend('Lucy','Gauss','Location','southwest');
    set(leg,'Interpreter','latex','FontSize',30);
   end
end