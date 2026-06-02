function SaveData(vertex,edge,tri,Ebz,Esz,eps,matrix,str,str2,nn)

save(str2+"vertex_"+str+string(nn)+".txt","vertex","-ascii");

fid = fopen(str2+"edge_"+str+string(nn)+".txt",'wt');
fprintf(fid,'%g %g\n',edge');
fclose(fid);

fid = fopen(str2+"tri_"+str+string(nn)+".txt",'wt');
fprintf(fid,'%g %g %g\n',tri');
fclose(fid);

save(str2+"Ebz_"+str+string(nn)+".txt","Ebz","-ascii");
save(str2+"Esz_"+str+string(nn)+".txt","Esz","-ascii");
save(str2+"eps_"+str+string(nn)+".txt","eps","-ascii");

A=matrix.K;
[Ai,Aj,Av]=find(A);
Aij=[Ai Aj];
Av=[real(Av) imag(Av)];
b=matrix.L;
b=[real(b) imag(b)];

fid = fopen(str2+"Aij_"+str+string(nn)+".txt",'wt');
fprintf(fid,'%g %g\n',Aij');
fclose(fid);

save(str2+"Av_"+str+string(nn)+".txt","Av","-ascii");
save(str2+"b_"+str+string(nn)+".txt","b","-ascii");

end