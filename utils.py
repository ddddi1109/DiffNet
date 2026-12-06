import math
import os
import time

import numpy as np
import random
import torch.nn.functional as F
import visdom
from scipy import interpolate
import torch
from scipy.linalg import circulant
from torchvision.transforms import transforms
from tqdm import tqdm
import matplotlib.cm as cm

data_len_adjust_gap = [-5, -4, -3, 3, 4, 5]


class CACFAR:
    """
    Cell Averaging CFAR Algorithm
    """

    def __init__(self, pfa=5e-2, n=16, n_guard=8):
        self.N = n
        self.N_2 = self.N // 2
        self.n_guard = n_guard
        self.pfa = pfa
        self.n2_guard = n_guard // 2
        self.alpha_const = self.calculate_cfar_constant()

    def detect(self, range_cells):
        if self.N > range_cells.size:
            raise ImportError("range cell vector too short for given value of N")

        range_cells_squared = self.square_detector(range_cells)
        noise_statistics = self._estimate_noise(range_cells_squared)
        threshold_vector = noise_statistics * self.alpha_const
        thresholded_range_cells = range_cells_squared > threshold_vector

        '''
        # plt.figure()
        plt.plot(range_cells_squared, label="profile range")
        plt.plot(threshold_vector, c="orange", label="thresholds")
        # for id in thresholded_range_cells:
        #    plt.scatter(id, range_cells_squared[id], c="red")
        plt.legend(loc="best")
        plt.xlabel('range cells')
        plt.ylabel('power |y|^2')
        plt.title(f"CA CFAR, P_FA =  {self.pfa}")
        plt.grid()
        plt.show()
        '''

        return thresholded_range_cells

    def _estimate_noise(self, range_cells):
        # estimate the mean value of the reference window (noise)
        leading_noise_ref_cells, lagging_noise_ref_cells = self.obtain_reference_window(range_cells)
        leading_noise = np.mean(leading_noise_ref_cells, axis=1)
        lagging_noise = np.mean(lagging_noise_ref_cells, axis=1)
        noise_statistics = np.mean(np.vstack((leading_noise, lagging_noise)), axis=0)

        return noise_statistics

    def obtain_reference_window(self, range_cells):
        # case 1: unsymmetrical window at left bound (terms leading and lagging loose their meaning for unsymmetry)
        num_cuts_with_unsym_win = self.n2_guard + self.N_2  # cut = cell under test
        cells_left = range_cells[:1 + self.n_guard + self.N]
        cells_left_rolled = circulant(cells_left).T
        cells_left_rolled[1:] = np.flip(cells_left_rolled[1:], axis=0)
        cells_left_rolled = cells_left_rolled[:num_cuts_with_unsym_win]

        leading_noise_cells_left = cells_left_rolled[:, 1 + self.n2_guard: 1 + self.n2_guard + self.N_2]
        lagging_noise_cells_left = cells_left_rolled[:, 1 + self.n2_guard + self.N_2: 1 + self.n2_guard + self.N]

        # case 2: symmetrical window middle part
        num_cells_with_sym_win = range_cells.size - 2 * num_cuts_with_unsym_win
        cells_rolled = circulant(range_cells).T
        cells_rolled[1:] = np.flip(cells_rolled[1:], axis=0)
        cells_rolled = cells_rolled[:num_cells_with_sym_win]

        lagging_noise_cells_middle = cells_rolled[:num_cells_with_sym_win, :self.N_2]
        leading_noise_cells_middle = cells_rolled[:num_cells_with_sym_win,
                                     1 + self.n_guard + self.N_2: 1 + self.n_guard + self.N]

        # case 3: unsymmetrical window right bound
        cells_right = range_cells[-(1 + self.n_guard + self.N):]
        cells_right_rolled = circulant(cells_right).T
        cells_right_rolled[1:] = np.flip(cells_right_rolled[1:], axis=0)
        cells_right_rolled = cells_right_rolled[1:num_cuts_with_unsym_win + 1]

        lagging_noise_cells_right = cells_right_rolled[:, :self.N_2]
        leading_noise_cells_right = cells_right_rolled[:, -self.N_2:]

        lagging_noise_cells = np.concatenate((lagging_noise_cells_left,
                                              lagging_noise_cells_middle,
                                              lagging_noise_cells_right), axis=0)

        leading_noise_cells = np.concatenate((leading_noise_cells_left,
                                              leading_noise_cells_middle,
                                              leading_noise_cells_right), axis=0)

        return leading_noise_cells, lagging_noise_cells

    def calculate_cfar_constant(self):
        # calculate alpha
        alpha_const = self.N * (self.pfa ** (-1 / self.N) - 1)
        print(f"CFAR constant = {alpha_const}")

        return alpha_const

    def square_detector(self, ref_range_cells):
        squared_range_cells = np.square(np.abs(ref_range_cells))

        return squared_range_cells


def generate_cfar_mask(rai_root, cfar_mask_path):
    cfar = CACFAR()
    filename_set = os.listdir(os.path.join(rai_root))

    for filename in tqdm(filename_set):
        rais = np.load(os.path.join(rai_root, filename))
        cfar_mask = np.zeros_like(rais, dtype=bool)
        for f_i, frame in enumerate(rais):
            for a_i in range(frame.shape[1]):
                range_mask = cfar.detect(frame[:, a_i])
                cfar_mask[f_i, :, a_i] = range_mask[:]

        np.save(os.path.join(cfar_mask_path, filename), cfar_mask)

def cfar_guided_erase_fill_3d(seq,
                              erase_radius=(1, 1),
                              mode="erase",
                              erase_value=0.0,
                              fill_range=(0.5, 1.0),
                              **cfar_kwargs):
    """
    seq: [T, R, A]，每一帧是一张 RAI
    返回同shape的处理结果
    """
    seq = np.asarray(seq)
    T, H, W = seq.shape
    out = np.empty_like(seq)

    for t in range(T):
        out[t] = cfar_guided_erase_fill_2d(
            seq[t],
            erase_radius=erase_radius,
            mode=mode,
            erase_value=erase_value,
            fill_range=fill_range,
            **cfar_kwargs
        )

    return out


def cfar_2d_mask(rai,
                 guard_cells=(1, 1),
                 ref_cells=(4, 4),
                 pfa=1e-3):
    """
    简单 2D CA-CFAR，返回检测到目标单元的 boolean mask。
    rai: 2D array，单帧 RAI 幅度图（如果是复数请先取 abs）
    guard_cells: 保护单元 (gr, ga)
    ref_cells: 参考单元 (rr, ra)
    pfa: 期望虚警率
    """
    rai = np.asarray(rai)
    H, W = rai.shape

    gr, ga = guard_cells
    rr, ra = ref_cells

    win_r = rr + gr
    win_a = ra + ga

    # 窗口尺寸和参考单元数
    total_win_r = 2 * win_r + 1
    total_win_a = 2 * win_a + 1
    guard_win_r = 2 * gr + 1
    guard_win_a = 2 * ga + 1
    n_ref = total_win_r * total_win_a - guard_win_r * guard_win_a

    # 指数分布假设下的 CA-CFAR 系数（也可以当成经验参数）
    alpha = n_ref * (pfa ** (-1.0 / n_ref) - 1.0)

    # 参考单元 mask（保护区挖空）
    ref_mask = np.ones((total_win_r, total_win_a), dtype=bool)
    ref_mask[rr:rr + guard_win_r, ra:ra + guard_win_a] = False

    det_mask = np.zeros_like(rai, dtype=bool)

    # 遍历 CUT
    for i in range(win_r, H - win_r):
        for j in range(win_a, W - win_a):
            r0, r1 = i - win_r, i + win_r + 1
            a0, a1 = j - win_a, j + win_a + 1
            window = rai[r0:r1, a0:a1]

            ref_vals = window[ref_mask]
            noise_mean = ref_vals.mean()
            threshold = alpha * noise_mean

            if rai[i, j] > threshold:
                det_mask[i, j] = True

    # 3x3 局部非极大值抑制，只保留峰顶
    H, W = rai.shape
    peak_mask = det_mask.copy()
    for i in range(1, H - 1):
        for j in range(1, W - 1):
            if det_mask[i, j]:
                neigh = rai[i-1:i+2, j-1:j+2]
                if rai[i, j] < neigh.max():
                    peak_mask[i, j] = False

    return peak_mask


def cfar_guided_erase_fill_2d(rai,
                              erase_radius=(1, 1),
                              mode="erase",
                              erase_value=0.0,
                              fill_range=(0.5, 1.0),
                              **cfar_kwargs):
    """
    单帧 RAI：用 CFAR 找峰，然后在峰值附近做擦除/填充。
    rai: 2D array
    erase_radius: (dr, da)，要擦的半径
    mode: "erase" -> 设为 erase_value
          "fill"  -> 在 fill_range 里随机填充
    """
    rai = np.asarray(rai)
    H, W = rai.shape
    out = rai.copy()

    # 如果输入是复数，用幅度做检测
    if np.iscomplexobj(rai):
        det_input = np.abs(rai)
    else:
        det_input = rai

    peak_mask = cfar_2d_mask(det_input, **cfar_kwargs)

    dr, da = erase_radius
    peak_idx = np.argwhere(peak_mask)

    for (i, j) in peak_idx:
        r0 = max(0, i - dr)
        r1 = min(H, i + dr + 1)
        a0 = max(0, j - da)
        a1 = min(W, j + da + 1)

        if mode == "erase":
            out[r0:r1, a0:a1] = erase_value
        elif mode == "fill":
            low, high = fill_range
            out[r0:r1, a0:a1] = np.random.uniform(
                low, high, size=out[r0:r1, a0:a1].shape
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

    return out


def get_geometric_transform_mat(rotate_angle, rotate_center, scale_factor, scale_center):
    cos_b = np.cos(rotate_angle)
    sin_b = np.sin(rotate_angle)
    rotate_mat1 = np.array([[cos_b, -sin_b, rotate_center[0] * (1 - cos_b) + rotate_center[1] * sin_b],
                            [sin_b, cos_b, rotate_center[1] * (1 - cos_b) - rotate_center[1] * sin_b],
                            [0, 0, 1]])
    scaling_mat = np.array([[scale_factor[0], 0, scale_center[0] * (1 - scale_factor[0])],
                            [0, scale_factor[1], scale_center[1] * (1 - scale_factor[1])],
                            [0, 0, 1]])
    return rotate_mat1 @ scaling_mat


def spectrum_affine_transform(stm, translator=(0, 0), scaler=(1, 1)):
    affine = torch.zeros((2, 3))
    affine[0, 0] = scaler[0]
    affine[1, 1] = scaler[1]
    affine[0, 2] = translator[0]
    affine[1, 2] = translator[1]

    grid = F.affine_grid(affine, stm.size())
    stm = F.grid_sample(stm, grid)
    return stm


def random_geometric_features(datas, scale_range=(0.8, 1.2), rotate_range=(-np.pi / 12, np.pi / 12)):
    shape = datas.shape
    datas = datas.reshape(-1, shape[-1] * shape[-2])
    max_indexes = np.argmax(datas, axis=1)
    x, y = max_indexes // shape[-1], max_indexes % shape[-1]
    point_mat = np.stack([x, y, [1] * x.size], 0)
    distances = x ** 2 + y ** 2
    rotating_index = np.argmax(distances)
    rotate_angle = random.uniform(rotate_range[0], rotate_range[1])
    scale_center = (x.sum() / x.size, y.sum() / y.size)
    scale_factor = (random.uniform(scale_range[0], scale_range[1]), random.uniform(scale_range[0], scale_range[1]))
    mat = get_geometric_transform_mat(rotate_angle, (x[rotating_index], y[rotating_index]), scale_factor, scale_center)
    point_mat_new = mat @ point_mat
    delta_xy = np.around(point_mat_new - point_mat).astype(int)
    datas = datas.reshape(-1, shape[-1], shape[-2])
    datas = simple_shift_list(datas, delta_xy[0], delta_xy[1])
    return datas


def z_score(d):
    var = np.var(d)
    mean = np.mean(d)
    d = (d - mean) / np.sqrt(var + 1e-9)
    return d


def min_max_norm(d):
    min_v = np.min(d)
    max_v = np.max(d)
    d = (d - min_v) / (max_v - min_v + 1e-9)
    return d


def get_rgb(d):
    colormap = cm.jet(d)  # 使用 jet colormap
    # colormap 返回的是一个 [height, width, 4] 的 RGBA 图像
    # 如果只需要 RGB，可以丢弃 alpha 通道
    rgb_x = colormap[..., :3]
    # 如果你希望将其转换为 PyTorch 张量
    rgb_x = np.transpose(rgb_x, (2, 0, 1))  # (C, H, W) 格式
    return rgb_x


def random_data_len_adjust_2(datas, p=0.5, gap=None):
    if random.uniform(0, 1) > p:
        return datas
    if gap is None:
        gap = random.choice(data_len_adjust_gap)
    frame_num = len(datas)
    shape = datas.shape
    datas = datas.reshape(shape[0], -1)
    if gap < 0:
        remove_indexes = np.arange(np.abs(gap) - 1, frame_num, np.abs(gap))
        datas = np.delete(datas, remove_indexes, axis=0)
    elif gap > 0:
        insert_index = frame_num // gap
        if frame_num % gap == 0:
            insert_index = insert_index - 1
        new_data = np.zeros((frame_num + insert_index, datas.shape[-1]))
        i = 0
        count = gap
        for frame in datas:
            if count == 0:
                new_data[i] = (frame + new_data[i - 1]) / 2
                i = i + 1
                count = gap
            new_data[i] = frame
            i = i + 1
            count = count - 1
        datas = new_data
    if len(shape) == 3:
        datas = datas.reshape(-1, shape[-2], shape[-1])
    else:
        datas = datas.reshape(-1, shape[-3], shape[-2], shape[-1])

    return datas


def random_data_len_adjust(datas, p=0.5):
    frame_num = len(datas)
    shape = datas.shape
    datas = datas.reshape(-1, shape[-1] * shape[-2])
    if random.uniform(0, 1) > p:
        adjusted_frame_num = random.choice(np.arange(frame_num - frame_num // 3, frame_num - frame_num // 5 + 1))
        remove_indexes = random.sample(range(0, frame_num), frame_num - adjusted_frame_num)
        datas = np.delete(datas, remove_indexes, axis=0)
    else:
        adjusted_frame_num = random.choice(np.arange(frame_num + frame_num // 5, frame_num + frame_num // 3 + 1))
        # adjusted_frame_num = random.choice(
        #     [i for i in range(frame_num - (frame_num >> 1),
        #                       128 if frame_num > 64 else frame_num << 1)])
        gap = adjusted_frame_num - frame_num
        new_datas = np.zeros((adjusted_frame_num, datas.shape[-1]))
        gap = frame_num // gap
        n_i = 0
        new_datas[0] = datas[0]
        for i in range(1, frame_num):
            if i % gap == 0 and n_i + 1 < adjusted_frame_num:
                new_datas[n_i] = (datas[i - 1] + datas[i]) / 2
                n_i += 1
                new_datas[n_i] = datas[i]
            elif n_i < adjusted_frame_num:
                new_datas[n_i] = datas[i]
            n_i += 1
        if n_i < adjusted_frame_num:
            new_datas[n_i] = datas[-1]
        datas = new_datas
    datas = datas.reshape(-1, shape[-1], shape[-2])
    return datas


def simple_shift_list(datas, d_distance, d_angle):
    for i in range(len(d_distance)):
        if d_distance[i] > 0:
            datas[i, d_distance[i]:, :] = datas[i, :-d_distance[i], :]
            datas[i, :d_distance[i], :] = datas[i].min()
        elif d_distance[i] < 0:
            datas[i, :d_distance[i], :] = datas[i, -d_distance[i]:, :]
            datas[i, d_distance[i]:, :] = datas[i].min()
        if d_angle[i] > 0:
            datas[i, :, d_angle[i]:] = datas[i, :, :-d_angle[i]]
            datas[i, :, :d_angle[i]] = datas[i].min()
        elif d_angle[i] < 0:
            datas[i, :, :d_angle[i]] = datas[i, :, -d_angle[i]:]
            datas[i, :, d_angle[i]:] = datas[i].min()
    return datas


def simple_shift(datas, d_distance, d_angle):
    if d_distance > 0:
        datas[:, d_distance:, :] = datas[:, :-d_distance, :]
        datas[:, :d_distance, :] = datas.min(axis=(1, 2))[:, None, None]
    elif d_distance < 0:
        datas[:, :d_distance, :] = datas[:, -d_distance:, :]
        datas[:, d_distance:, :] = datas.min(axis=(1, 2))[:, None, None]
    if d_angle > 0:
        datas[:, :, d_angle:] = datas[:, :, :-d_angle]
        datas[:, :, :d_angle] = datas.min(axis=(1, 2))[:, None, None]
    elif d_angle < 0:
        datas[:, :, :d_angle] = datas[:, :, -d_angle:]
        datas[:, :, d_angle:] = datas.min(axis=(1, 2))[:, None, None]

    return datas


def crop(rxis, is_rdi):
    mean_rxi = np.mean(rxis, axis=(0, -1))
    if is_rdi:
        max_index = np.argmax(mean_rxi[5:]) + 5
    else:
        max_index = np.argmax(mean_rxi)
    rxis = simple_shift(rxis, rxis.shape[-2] // 2 - max_index, 0)
    return rxis


ratio_list = np.array([7 / 5, 6 / 5, 5 / 6, 5 / 7])


def random_rdi_speed(rdis, ratio=None):
    if ratio is None:
        ratio = random.choice(ratio_list)
    if len(rdis.shape) > 3:
        new_rdis = []
        for i in range(rdis.shape[1]):
            new_rdis.append(resample(rdis[:, i], ratio)[:, None])
        new_rdis = np.concatenate(new_rdis, axis=1)
    else:
        new_rdis = resample(rdis, ratio)
    return new_rdis


def random_fill(d, n_local=3, box_size=2, value=0, ratio=0.2):
    if np.random.uniform(0, 1) > ratio:
        return d
    w = d.shape[-1]
    h = d.shape[-2]
    d_aug = np.zeros_like(d)
    d_aug[:] = d[:]
    n_erasing = np.random.randint(1, n_local + 1)
    erasing_idx = np.random.choice(w * h, n_erasing, replace=False, p=None)
    e_i_list = erasing_idx // w
    e_j_list = erasing_idx % w
    for i in range(len(e_i_list)):
        e_i_left = np.clip(e_i_list[i] - 1, 0, h - 1)
        e_i_right = np.clip(e_i_list[i] + box_size, 0, h - 1)
        e_j_left = np.clip(e_j_list[i] - box_size, 0, w - 1)
        e_j_right = np.clip(e_j_list[i] + box_size, 0, w - 1)
        temp_value = value if isinstance(value, int) else np.random.uniform(value[0], value[1])
        d_aug[:, e_i_left: e_i_right, e_j_left:e_j_right] = temp_value
    return d_aug


def resample_time(rdis, ratio):
    rdis = np.transpose(rdis, (2, 1, 0))
    x = np.linspace(0, 1, rdis.shape[2])  # 比率为1.5
    y = np.linspace(0, 1, rdis.shape[1])
    new_x = np.linspace(0, 1, int(rdis.shape[2] * ratio))
    new_rdis = np.empty((rdis.shape[0], rdis.shape[1], len(new_x)))
    for i, rdi in enumerate(rdis):
        f = interpolate.interp2d(x, y, rdi, kind='linear')
        new_rdis[i] = f(new_x, y)
    new_rdis = np.transpose(new_rdis, (2, 1, 0))
    return new_rdis


def resample(rdis, ratio):
    new_rdis = np.zeros_like(rdis)
    # 定义x和y的坐标
    x = np.linspace(0, 1, rdis.shape[2])  # 比率为1.5
    y = np.linspace(0, 1, rdis.shape[1])
    # 定义新的x和y的坐标，按比率重新采样
    new_x = np.linspace(0, 1, int(rdis.shape[2] * ratio))
    for i, rdi in enumerate(rdis):
        # 创建插值函数
        f = interpolate.interp2d(x, y, rdi, kind='linear')

        # 对新的x和y坐标进行插值
        len_x = len(new_x)

        if len_x > rdi.shape[1]:
            center_x = int(len_x / 2)
            left_s = rdi.shape[1] // 2
            right_s = rdi.shape[1] - left_s
            new_rdis[i] = f(new_x, y)[:, center_x - left_s:center_x + right_s]
        else:
            center_x = int(rdi.shape[1] / 2)
            left_s = len_x // 2
            right_s = len_x - left_s
            new_rdis[i, :, center_x - left_s:center_x + right_s] = f(new_x, y)[:, :]

    new_rdis = resample_time(new_rdis, ratio)

    return new_rdis


def get_after_conv_size(size, kernel_size, layer, dilation=1, padding=0, stride=1, reduction=1):
    size = (size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    size = math.ceil(size / reduction)
    if layer == 1:
        return size
    else:
        return get_after_conv_size(size, kernel_size, layer - 1, dilation, padding, stride, reduction)


def get_track(rai):
    # rai_max = np.max(rai, axis=0)
    a_mean = np.mean(rai, axis=-1)
    r_mean = np.mean(rai, axis=-2)
    # rai_std = np.std(rai, axis=0)
    global_track = np.concatenate((a_mean[None, :, :], r_mean[None, :, :]), axis=0)
    return global_track


td_transform = transforms.Compose([
    transforms.Resize((224, 224)),
])


def rdi_complex_to_single(rai_path, target_path):
    d = np.load(rai_path)
    d = np.sqrt(d[:, 0::2] ** 2 + d[:, 1::2] ** 2)
    d = np.mean(d, axis=1)
    d = d - np.mean(d, axis=0)[None, :]
    d[d < 0] = 0
    d[:, :, 15:18] = 0
    np.save(target_path, d.astype(np.float32))


def generate_single_rdi(rdi_root, target_root):
    rai_filenames = os.listdir(rdi_root)
    for filename in tqdm(rai_filenames):
        if filename.endswith('.npy'):
            rdi_complex_to_single(os.path.join(rdi_root, filename), os.path.join(target_root, filename))


def rais_to_time_frequency(rai_path, target_path):
    rai = np.load(rai_path)
    rai = z_score(rai)
    time_angle = np.mean(rai, axis=-2)[None, :]
    time_range = np.mean(rai, axis=-1)[None, :]
    input_data = np.concatenate((time_range, time_angle), axis=0)
    input_data = torch.from_numpy(input_data)
    input_data = td_transform(input_data)
    input_data = input_data.numpy()
    np.save(target_path, input_data.astype(np.float32))


def generate_time_doppler(rai_root, target_root):
    rai_filenames = os.listdir(rai_root)
    for filename in tqdm(rai_filenames):
        if filename.endswith('.npy'):
            rais_to_time_frequency(os.path.join(rai_root, filename), os.path.join(target_root, filename))


class ReflectionMaskGenerator:
    def __init__(self, size=32, freq=10, h_range=(1, 3), w_range=(0, 2)):
        self.freq = freq
        self.size = size
        self.h_range = h_range
        self.w_range = w_range
        sinc_list = (np.arange(self.size * 2) - self.size) / self.size
        sinc_list[self.size] = 1e-9
        sinc_list = self.sinc(self.freq, sinc_list)
        sinc_list = (sinc_list - sinc_list.min()) / (sinc_list.max() - sinc_list.min())
        for i in range(1, len(sinc_list) - 1):
            if sinc_list[i - 1] > sinc_list[i] > sinc_list[i + 1]:
                cor_amp = 1 * 0.6 ** (abs(i - self.size) // (2 * self.size // self.freq))
                sinc_list[i - 1] = cor_amp
                sinc_list[i] = cor_amp
                sinc_list[i + 1] = cor_amp
        self.template = sinc_list
        self.moving_pattern = [(0.2, 1, 1, 2), (1, 2, 0.2, 1), (0.2, 1, 0.2, 1)]

    @staticmethod
    def sinc(f, t):
        return np.sin(f * np.pi * t) / (t * np.pi * f)

    @staticmethod
    def get_box(d, data_len, box_range, speed):
        pre_x = np.random.randint(4, d - 4)
        p = np.random.rand(1)
        if p < 0.2:
            x = np.random.uniform(-1, 1, data_len)
        elif p < 0.6:
            x = np.random.uniform(-0.2, 1, data_len)
        else:
            x = np.random.uniform(-1, 0.2, data_len)

        x = x * speed
        # x = np.ones(data_len) * 4
        x[0] = pre_x
        y = np.zeros(len(x), dtype=int)
        y[0] = pre_x
        momentum = 0
        m_ratio = random.uniform(0, 0.2)
        # m_ratio = 0.8
        random_bounds = np.random.randint(1, 4)
        # random_bounds = np.round(random_bounds)
        for i in range(1, data_len):
            momentum = (1 - m_ratio) * x[i] + m_ratio * momentum
            # y[i] = momentum
            x[i] = x[i - 1] + momentum
            y[i] = np.clip(int(x[i]), random_bounds, d - random_bounds)
        box_hw = np.random.randint(box_range[0], box_range[1] + 1, data_len)
        left = np.clip(y - box_hw, 0, d - 1)
        right = np.clip(y + box_hw + 1, 0, d - 1)
        return left, right, y

    def moving_reflection(self, shape, speed, h_range=(1, 1), w_range=(0, 2), start_idx=None, end_idx=None):
        # def generate_reflection(shape, speed=(3, 3), h_range=(0, 0), w_range=(0, 0)):
        data_len = shape[0]
        width, height = shape[-1], shape[-2]
        x_speed = np.random.uniform(speed[0], speed[1])
        y_speed = np.random.uniform(speed[2], speed[3])
        x_left, x_right, ref_h_index = self.get_box(height, data_len, h_range, x_speed)
        y_left, y_right, ref_w_index = self.get_box(width, data_len, w_range, y_speed)

        # mask = np.random.randn(shape[0], shape[1], shape[2])
        # mask = np.random.randn(shape[0] * shape[1] * shape[2]) * 0.01
        # mask = np.reshape(mask, shape)
        reflection_mask = -0.01 * np.ones(shape)
        # v = np.random.randint(1, 15, data_len)
        # end_idx = data_len if end_idx < 0 or end_idx == start_idx else end_idx
        noise_frame_mask = np.zeros(data_len, dtype=bool)
        start_idx = np.random.randint(0, data_len - 5) if start_idx is None else start_idx
        end_idx = np.random.randint(start_idx + 2, data_len) if end_idx is None else end_idx
        noise_frame_mask[start_idx:end_idx] = True
        for i in range(data_len):
            s = y_left[i]
            t = y_right[i]
            center = (s + t) // 2
            temp = self.template[width - center: 2 * width - center]
            # mask[i, :, :] = temp.min()
            amp = 1
            reflection_mask[i, x_left[i]:x_right[i], :] += temp[None, :] * amp
            reflection_mask[i, x_left[i]:x_right[i], y_left[i]:y_right[i]] = amp

        return reflection_mask, noise_frame_mask, ref_h_index

    def generate_reflection(self, shape, start_idx=None, end_idx=None, num_noise=1):
        # def generate_reflection(shape, speed=(3, 3), h_range=(0, 0), w_range=(0, 0)):
        # n = np.random.randint(1, 3)
        inf = random.choice(self.moving_pattern)
        reflection_mask, noise_frame_mask, ref_h_index = self.moving_reflection(shape, inf, self.h_range, self.w_range)

        return reflection_mask, noise_frame_mask, ref_h_index


'''
def get_box(d, data_len, box_range, speed):
    pre_x = np.random.randint(4, d - 4)
    p = np.random.rand(1)
    if p < 0.4:
        x = np.random.uniform(1, 1, data_len)
    elif p < 0.7:
        x = np.random.uniform(-0.2, 1, data_len)
    else:
        x = np.random.uniform(-1, 0.2, data_len)

    x = x * speed
    # x = np.ones(data_len) * 4
    x[0] = pre_x
    y = np.zeros(len(x), dtype=int)
    y[0] = pre_x
    momentum = 0
    m_ratio = random.uniform(0, 0.2)
    # m_ratio = 0.8
    for i in range(1, data_len):
        momentum = x[i] + m_ratio * momentum
        # y[i] = momentum
        x[i] = x[i - 1] + momentum
        y[i] = np.clip(int(x[i]), 4, d - 4)
    box_hw = np.random.randint(box_range[0], box_range[1] + 1, size=data_len)
    left = np.clip(y - box_hw, 0, d - 1)
    right = np.clip(y + box_hw + 1, 0, d - 1)
    return left, right, y


def sinc(f, t=10):
    return np.sin(t * np.pi * f) / (t * np.pi * f)



sinc_list = (np.arange(64) - 32) / 32
sinc_list[32] = 1e-9
sinc_list = sinc(sinc_list)
sinc_list = (sinc_list - sinc_list.min())/(sinc_list.max() - sinc_list.min())
for i in range(1, len(sinc_list) - 1):
    if sinc_list[i-1] > sinc_list[i] > sinc_list[i + 1]:
        cor_amp = 1 * 0.6 ** (abs(i - 32) // 6)
        sinc_list[i-1] = cor_amp
        sinc_list[i] = cor_amp
        sinc_list[i+1] = cor_amp



# sinc_list = (sinc_list - np.min(sinc_list))/(np.max(sinc_list) - np.min(sinc_list))


def multipath_reflection(rai):
    distance_shift = np.random.randint(3, 11)
    angle_shift = np.random.randint(-10, 11)
    multipath_ref = simple_shift(rai, distance_shift, angle_shift)
    return multipath_ref


def moving_reflection(shape, speed, h_range=(1, 1), w_range=(0, 2)):
    # def generate_reflection(shape, speed=(3, 3), h_range=(0, 0), w_range=(0, 0)):
    data_len = shape[0]
    width, height = shape[-1], shape[-2]
    x_speed = np.random.uniform(speed[0], speed[1])
    y_speed = np.random.uniform(speed[2], speed[3])
    x_left, x_right, x = get_box(height, data_len, h_range, x_speed)
    y_left, y_right, y = get_box(width, data_len, w_range, y_speed)

    # mask = np.random.randn(shape[0], shape[1], shape[2])
    # mask = np.random.randn(shape[0] * shape[1] * shape[2]) * 0.01
    # mask = np.reshape(mask, shape)
    mask = -0.01 * np.ones(shape)
    # v = np.random.randint(1, 15, data_len)
    # end_idx = data_len if end_idx < 0 or end_idx == start_idx else end_idx
    d_mask = np.zeros(data_len, dtype=bool)
    start_idx = np.random.randint(0, data_len - 5)
    end_idx = np.random.randint(start_idx, data_len)
    for i in range(data_len):
        if x_left[i] == x_right[i] or not (start_idx <= i <= end_idx):
            continue
        d_mask[i] = True
        s = y_left[i]
        t = y_right[i]
        center = (s + t) // 2
        temp = sinc_list[width - center: 2 * width - center]
        # mask[i, :, :] = temp.min()
        amp = 1
        mask[i, x_left[i]:x_right[i], :] += temp[None, :] * amp
        mask[i, x_left[i]:x_right[i], y_left[i]:y_right[i]] = amp

    return mask, d_mask, x


moving_inf = [(0.2, 1, 1, 2), (1, 2, 0.2, 1), (0.2, 1, 0.2, 1)]


def instance_norm(rai):
    rai_mean = np.mean(rai, axis=(-1, -2), keepdims=True)
    rau_std = np.std(rai, axis=(-2, -1), keepdims=True)
    rai = (rai - rai_mean) / (rau_std + 1e-9)
    return rai


def generate_reflection(shape, h_range=(1, 2), w_range=(0, 2)):
    # def generate_reflection(shape, speed=(3, 3), h_range=(0, 0), w_range=(0, 0)):
    # n = np.random.randint(1, 3)
    inf = random.choice(moving_inf)
    mask, d_mask, x = moving_reflection(shape, inf, h_range, w_range)

    return mask, d_mask, x
'''

if __name__ == '__main__':
    viz = visdom.Visdom(env='reflection', port=6006)
