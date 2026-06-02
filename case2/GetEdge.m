function edge=GetEdge(tri)

el2no=tri';
n1=el2no([1 1 2],:);
n2=el2no([2 3 3],:);
el_ed2no_array=[n1(:) n2(:)];
[edge,~,~]=unique(el_ed2no_array,'rows');

end