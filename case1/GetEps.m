function eps=GetEps(vertex,model)

[~, m2]=mphmeshstats(model);
vertex2=m2.vertex';

nbr=length(vertex);
index=zeros(nbr,1);
for i=1:nbr
    [~,temp_index]=ismember(vertex(i,:),vertex2,'rows');
    index(i)=temp_index;
end

eps=complex(zeros(nbr,1));
num_eps=zeros(nbr,1);

tri=m2.elem{2}'+1;
domain=m2.elementity{2};
nbr2=length(tri);
for i=1:nbr2
    if (domain(i)==1)
        tempEps=1;
    else
        tempEps=1.45*1.45;
    end

    for j=1:3
        temp_n=tri(i,j);
        eps(temp_n)=eps(temp_n)+tempEps;
        num_eps(temp_n)=num_eps(temp_n)+1;
    end
end

eps=eps(index)./num_eps(index);
eps=[real(eps) imag(eps)];

end