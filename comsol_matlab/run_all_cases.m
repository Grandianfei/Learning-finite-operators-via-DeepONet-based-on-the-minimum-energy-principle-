%RUN_ALL_CASES Generate raw COMSOL datasets for Cases I, II, and III.
%
%   Run from the repository root with COMSOL LiveLink for MATLAB active.
%   Outputs raw .mat archives under raw_data/ that are subsequently converted
%   to Dirichlet-eliminated .npz files by src/prepare_data.py.

clc; clear;

model_dir = fullfile('..', 'comsol_models');
out_dir = fullfile('..', 'raw_data');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

% Case I: Unit square with homogeneous Dirichlet BC (E_z = 0, u|_dOmega = -g).
case1_dir = fullfile(out_dir, 'case1');
if ~exist(case1_dir, 'dir'), mkdir(case1_dir); end
generate_comsol_dataset( ...
    fullfile(model_dir, 'ellipse_case1.mph'), ...
    fullfile(case1_dir, 'Train_data_A1_847.mat'));
format_dataset( ...
    fullfile(case1_dir, 'Train_data_A1_847.mat'), ...
    fullfile(case1_dir, 'deepOnet_data_A1_847.mat'), ...
    fullfile(case1_dir, 'idx_A1_847.mat'), 0.05, 42);

% Case II: Unit square with nonhomogeneous Dirichlet BC (E_z = 1, u|_dOmega = 1 - g).
case2_dir = fullfile(out_dir, 'case2');
if ~exist(case2_dir, 'dir'), mkdir(case2_dir); end
generate_comsol_dataset( ...
    fullfile(model_dir, 'ellipse_case2.mph'), ...
    fullfile(case2_dir, 'Train_data_A1_847.mat'));
format_dataset( ...
    fullfile(case2_dir, 'Train_data_A1_847.mat'), ...
    fullfile(case2_dir, 'deepOnet_data_A1_847.mat'), ...
    fullfile(case2_dir, 'idx_A1_847.mat'), 0.05, 42);

% Case III: Multi-geometry dataset (Square, Cross, Trapezoid, Pentagon).
case3_dir = fullfile(out_dir, 'case3');
if ~exist(case3_dir, 'dir'), mkdir(case3_dir); end
shape_ids = [1, 3, 4, 5];
merged_Matrix = [];
merged_eps = [];
merged_Ebz = [];

for idx = 1:length(shape_ids)
    sid = shape_ids(idx);
    mph_path = fullfile(model_dir, sprintf('ellipse_case%d.mph', sid));
    mat_path = fullfile(case3_dir, sprintf('Train_data_A%d_847.mat', sid));
    generate_comsol_dataset(mph_path, mat_path);
    part = load(mat_path);
    merged_Matrix = [merged_Matrix, part.Matrix]; %#ok<AGROW>
    merged_eps = [merged_eps; part.eps_all]; %#ok<AGROW>
    merged_Ebz = [merged_Ebz; part.Ebz_all]; %#ok<AGROW>
end

Matrix = merged_Matrix;
eps_all = merged_eps;
Ebz_all = merged_Ebz;
merged_path = fullfile(case3_dir, 'Train_data_Merged_All.mat');
save(merged_path, 'Matrix', 'eps_all', 'Ebz_all', '-v7.3');

% 80/20 split (2,710 train / 678 test) matching Section 4.1 of the manuscript.
format_dataset( ...
    merged_path, ...
    fullfile(case3_dir, 'deepOnet_data_C1_3388.mat'), ...
    fullfile(case3_dir, 'idx_Merged_All.mat'), 0.20, 42);
