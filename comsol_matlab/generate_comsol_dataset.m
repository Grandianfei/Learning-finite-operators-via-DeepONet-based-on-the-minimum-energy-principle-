function generate_comsol_dataset(mph_file, output_mat)
%GENERATE_COMSOL_DATASET Sweep 847 elliptical Gaussian excitations in COMSOL.
%
%   generate_comsol_dataset(mph_file, output_mat)
%
%   Loads a COMSOL Multiphysics (.mph) model via LiveLink for MATLAB and runs
%   the parametric sweep over the three-parameter elliptical Gaussian family:
%       w_a   in [0.15, 0.25] m  (11 values, step 0.01 m)
%       w_b   in [0.15, 0.25] m  (11 values, step 0.01 m)
%       alpha in [0, pi/2] rad   ( 7 values, step pi/12 = 15 deg)
%   yielding 7 x 11 x 11 = 847 configurations per geometry.
%
%   For each sample, the script exports:
%     - Sparse assembled FEM stiffness matrix (K -> Ai, Aj, Av) and load vector L,
%     - COMSOL reference nodal relative field Ez (used strictly for evaluation
%       and for the supervised DeepONet baseline),
%     - Normalized mesh node coordinates in [-1, 1]^2 and triangle connectivity,
%     - Background excitation g(x, y) and permittivity sampled on a 128 x 128 grid.
%
%   Requirements: COMSOL Multiphysics 6.0+ with LiveLink for MATLAB.

    wa_grid = 0.15:0.01:0.25;
    wb_grid = 0.15:0.01:0.25;
    alpha_grid = 0:pi/12:pi/2;

    n_wa = length(wa_grid);
    n_wb = length(wb_grid);
    n_alpha = length(alpha_grid);
    n_total = n_alpha * n_wa * n_wb;

    fprintf('Loading COMSOL model: %s (%d samples)\n', mph_file, n_total);
    model = mphload(mph_file);

    % 128 x 128 uniform sensor grid over [0, 1]^2 (y descending to match image indexing).
    grid_n = 128;
    x_range = linspace(0, 1, grid_n);
    y_range = linspace(1, 0, grid_n);
    [X, Y] = meshgrid(x_range, y_range);
    query_points = [X(:), Y(:)]';

    Matrix = cell(7, n_total);
    eps_all = zeros(n_total, grid_n, grid_n, 2);
    Ebz_all = zeros(n_total, grid_n, grid_n, 2);

    sample_idx = 0;
    for i = 1:n_alpha
        for j = 1:n_wa
            for k = 1:n_wb
                sample_idx = sample_idx + 1;

                % Update excitation parameters in COMSOL.
                model.param.set('theta', string(alpha_grid(i)));
                model.param.set('wa', string(wa_grid(j)) + '[m]');
                model.param.set('wb', string(wb_grid(k)) + '[m]');

                % Rebuild geometry/mesh and run the frequency-domain study.
                model.geom('geom1').run();
                model.mesh('mesh1').run();
                model.study('std1').run();

                % Extract mesh topology and nodal coordinates mapped to [-1, 1]^2.
                meshInfo = mphxmeshinfo(model);
                vertex = meshInfo.nodes.coords';
                tri = sort(meshInfo.elements.tri.dofs' + 1, 2);
                edge = get_edges(tri); %#ok<NASGU>

                % Sample material permittivity and background excitation on 128 x 128 grid.
                reps = mphinterp(model, 'real(material.epsilonr_iso)', 'coord', query_points)';
                ieps = mphinterp(model, 'imag(material.epsilonr_iso)', 'coord', query_points)';
                eps_grid = reshape([reps, ieps], grid_n, grid_n, 2);
                eps_grid(isnan(eps_grid)) = 0;

                rEbz = mphinterp(model, 'real(ewfd.Ebz)', 'coord', query_points)';
                iEbz = mphinterp(model, 'imag(ewfd.Ebz)', 'coord', query_points)';
                Ebz_grid = reshape([rEbz, iEbz], grid_n, grid_n, 2);

                % Extract FEM reference solution and assembled system matrices (K, L).
                u_sol = mphgetu(model, 'solnum', 1);
                sys = mphmatrix(model, 'sol1', 'out', {'K', 'L'}, 'complexfun', 'on');
                [Ai, Aj, Av] = find(sys.K);

                Matrix{1, sample_idx} = Ai;
                Matrix{2, sample_idx} = Aj;
                Matrix{3, sample_idx} = Av;
                Matrix{4, sample_idx} = sys.L;
                Matrix{5, sample_idx} = u_sol;
                Matrix{6, sample_idx} = vertex * 2 - 1;
                Matrix{7, sample_idx} = tri;

                eps_all(sample_idx, :, :, :) = eps_grid;
                Ebz_all(sample_idx, :, :, :) = Ebz_grid;
            end
        end
    end

    save(output_mat, 'Matrix', 'eps_all', 'Ebz_all', '-v7.3');
    fprintf('Saved raw COMSOL archive to %s\n', output_mat);
end
