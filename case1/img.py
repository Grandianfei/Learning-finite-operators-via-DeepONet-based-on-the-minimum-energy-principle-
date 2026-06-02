import scipy.io as sio
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
import re
import math

def calculate_gt_energy_stats(mat_path, batch_size=32):
    """
    直接从 .mat 文件中读取真解并计算能量参考值
    """
    data = sio.loadmat(mat_path)
    
    Ai_tr, Aj_tr, Av_tr = data['Ai_train'], data['Aj_train'], data['Av_train']
    b_tr, Ez_tr = data['b_train'], data['Ez_train']
    len_tr = data['coord_len_train'].flatten()
    num_train = Ez_tr.shape[0]
    
    train_total_energy = 0
    for i in range(num_train):
        Mi = int(len_tr[i])

        mask = (Ai_tr[i] > 0) & (Aj_tr[i] > 0)
        A = sp.csc_matrix((Av_tr[i, mask], (Ai_tr[i, mask]-1, Aj_tr[i, mask]-1)), shape=(Mi, Mi))
        u = Ez_tr[i, :Mi]
        b = b_tr[i, :Mi]

        e = 0.5 * np.dot(u, A.dot(u)) - np.dot(u, b)
        train_total_energy += e.real

    num_train_batches = math.ceil(num_train / batch_size)
    train_ref = train_total_energy / num_train_batches

    Ai_te, Aj_te, Av_te = data['Ai_test'], data['Aj_test'], data['Av_test']
    b_te, Ez_te = data['b_test'], data['Ez_test']
    len_te = data['coord_len_test'].flatten()
    num_test = Ez_te.shape[0]

    test_total_energy = 0
    for i in range(num_test):
        Mi = int(len_te[i])
        mask = (Ai_te[i] > 0) & (Aj_te[i] > 0)
        A = sp.csc_matrix((Av_te[i, mask], (Ai_te[i, mask]-1, Aj_te[i, mask]-1)), shape=(Mi, Mi))
        u = Ez_te[i, :Mi]
        b = b_te[i, :Mi]
        e = 0.5 * np.dot(u, A.dot(u)) - np.dot(u, b)
        test_total_energy += e.real
    
    test_ref = test_total_energy 

    return train_ref, test_ref

def plot_residual_from_log(log_path, mat_path):

    train_ref, test_ref = calculate_gt_energy_stats(mat_path, batch_size=32)
    
    print("-" * 40)
    print(f"训练集理论参考能量 (Train Ref): {train_ref:.6f}")
    print(f"测试集理论参考能量 (Test Ref): {test_ref:.6f}")
    print("-" * 40)

    epochs, train_loss_list, test_loss_list = [], [], []
    pattern = re.compile(r"Epoch (\d+), Total Loss: ([-+]?\d*\.\d+|\d+), test Loss ([-+]?\d*\.\d+|\d+)")

    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                epochs.append(int(match.group(1)))
                train_loss_list.append(float(match.group(2)))
                test_loss_list.append(float(match.group(3)))

    epochs = np.array(epochs)
    train_loss = np.array(train_loss_list)
    test_loss = np.array(test_loss_list)

    train_res = np.abs(train_loss - train_ref) / np.abs(train_ref)
    test_res = np.abs(test_loss - test_ref) / np.abs(test_ref)

    plt.rcParams["font.family"] = "Times New Roman"
    
    fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
    
    ax.semilogy(epochs, train_res, label='Train Residual', color='#1f77b4', lw=2.0, alpha=0.8)
    ax.semilogy(epochs, test_res, label='Test Residual', color='#ff7f0e', lw=2.0, alpha=0.8)

    ax.set_title('Normalized Energy Residual Convergence', fontsize=24, fontweight='bold', pad=20)
    
    ax.set_xlabel('Epochs', fontsize=22)
    ax.set_ylabel('Relative Difference (Log Scale)', fontsize=22)
    
    ax.tick_params(axis='both', which='major', labelsize=16)
    ax.tick_params(axis='both', which='minor', labelsize=12)

    ax.legend(fontsize=24, frameon=True, loc='upper right')

    ax.grid(True, which="both", ls="-", alpha=0.2, color='gray')
    
    plt.tight_layout()
    
    plt.savefig('case1\\results\energy_residual_large_font.png', bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    mat_file = "case1\deepOnet_data_A1_847.mat"
    log_file = "case1\\results\pidn_output_4293.txt"
    plot_residual_from_log(log_file, mat_file)