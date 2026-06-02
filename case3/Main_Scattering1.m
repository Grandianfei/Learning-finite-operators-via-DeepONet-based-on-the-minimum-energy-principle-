clc
clear all

%model

%l1=150:30:300;
%cx=(rand(4,1)-0.5)*1000;
%cy=(rand(4,1)-0.5)*1000;
wa=0.15:0.01:0.25;
wb=0.15:0.01:0.25;
theta=0:pi/12:pi/2;
%theta=0;
% theta=0:pi/4:1.75*pi;
%nbr1=length(l1);
%nbr2=length(cx);
%nbr3=length(cy);
nbr2=length(wa);
nbr3=length(wb);
nbr4=length(theta);
%all_num=nbr1*nbr2*nbr3*nbr4;

model=mphload('ellipse_case1');

fprintf('开始合并数据集111...\n');

nn=0;
for i = 1:nbr4
    for j = 1:nbr3
        for k = 1:nbr2
            
            nn=nn+1;
            model.param.set('theta',string(theta(i)));
            model.param.set('wa',string(wa(j))+'[m]');
            model.param.set('wb',string(wb(k))+'[m]');

            geom=model.geom('geom1');
            geom.run();

            mesh=model.mesh('mesh1');
            mesh.run();

            model.study('std1').run();
            
            meshInfo = mphxmeshinfo(model);
            vertex=meshInfo.nodes.coords';
            tri=sort(meshInfo.elements.tri.dofs'+1,2);
            edge=GetEdge(tri);
            n = 128;  % 64x64 
            x_range = linspace(0, 1, n);
            y_range = linspace(1, 0, n);
            [X, Y] = meshgrid(x_range, y_range);
            points = [X(:), Y(:)];
            reps=mphinterp(model, 'real(material.epsilonr_iso)', 'coord', points')';
            ieps=mphinterp(model, 'imag(material.epsilonr_iso)', 'coord', points')';
            eps=[reps ieps];
            eps = reshape(eps, 128, 128, 2);
            eps(isnan(eps)) = 0;

            rEbz=mphinterp(model, 'real(ewfd.Ebz)', 'coord', points')';
            iEbz=mphinterp(model, 'imag(ewfd.Ebz)', 'coord', points')';
            Ebz=[rEbz iEbz];
            Ebz = reshape(Ebz, 128, 128, 2);
            Ebz(isnan(Ebz)) = 0;

            x = mphgetu(model,'solnum',1);
            rEsz=real(x);
            iEsz=imag(x);
            Esz=[rEsz iEsz];
            matrix = mphmatrix(model, 'sol1', 'out',{'K','L'},'complexfun','on');

            % figure('visible','off');
            % PlotE(vertex,tri,rEsz,0);
            % saveas(gcf, 'scaA1_fig\rEsz_scaA1_'+string(nn), 'png');
            % PlotE(vertex,tri,iEsz,0);
            % saveas(gcf, 'scaA1_fig\iEsz_scaA1_'+string(nn), 'png');
            % epsilon=GetEps(vertex,model);
            % PlotE(vertex,tri,epsilon(:,1),1);
            % saveas(gcf, 'scaA1_fig\mesh_scaA1_'+string(nn), 'png');

            % SaveData(vertex,edge,tri,Ebz,Esz,eps,matrix,'scaA1_','scaA1_data\',nn);

            A=matrix.K;
            [Ai,Aj,Av]=find(A);
            Matrix{1,nn}= Ai;
            Matrix{2,nn}= Aj;
            Matrix{3,nn}= Av;
            Matrix{4,nn}= matrix.L;
            Matrix{5,nn}= x;
            Matrix{6,nn}= vertex*2-1;
            Matrix{7,nn}= tri;
            eps_all(nn,:,:,:)=eps;
            Ebz_all(nn,:,:,:)=Ebz;
            close all;
        end
    end
end

save("Train_data_A1_847","Matrix","eps_all",'Ebz_all');