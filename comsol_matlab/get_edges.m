function edge = get_edges(tri)
%GET_EDGES Return unique undirected mesh edges from triangle connectivity.
%
%   edge = get_edges(tri) takes an (N_tri x 3) vertex-index array and returns
%   the sorted list of unique edges (N_edge x 2).

    el2no = tri';
    n1 = el2no([1 1 2], :);
    n2 = el2no([2 3 3], :);
    all_edges = [n1(:), n2(:)];
    edge = unique(all_edges, 'rows');
end
