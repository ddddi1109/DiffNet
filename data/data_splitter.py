import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import visdom
from torch.utils.data.dataset import Dataset

from utils import z_score, min_max_norm, simple_shift, random_geometric_features, random_data_len_adjust_2, \
    random_rdi_speed, crop, random_fill

data_type_map = {
    'RANGE_ANGLE_IMAGE': 0,
    'TIME_RANGE_ANGLE_IMAGE': 1,
    'COMPLEX_RANGE_DOPPLER': 2,
    'SINGLE_RANGE_DOPPLER': 3,
    'CROPPED_RANGE_DOPPLER_IMAGER': 4,
    'TIME_RANGE_DOPPLER_IMAGE': 5,
    'CROPPED_RANGE_ANGLE_IMAGER': 6,
    'TIME_RANGE_DOPPLER_ANGLE_IMAGE': 7
}


def do_noting(d, dtype):
    return d


def crop_rxi(d, dtype):
    return crop(d, dtype == data_type_map['CROPPED_RANGE_DOPPLER_IMAGER'])




preprocessing_func = {
    0: do_noting,
    1: do_noting,
    2: do_noting,
    3: do_noting,
    4: crop_rxi,
    5: crop_rxi,
    6: do_noting,
    7: do_noting,
    8: do_noting,
    9: do_noting,
    10: do_noting,
}


def data_normalization(d, label=None, data_type=0, filename=''):
    if data_type == data_type_map['TIME_RANGE_ANGLE_IMAGE'] \
            or data_type == data_type_map['TIME_RANGE_DOPPLER_IMAGE'] \
            or data_type == data_type_map['TIME_RANGE_DOPPLER_ANGLE_IMAGE']:
        for channel_i in range(len(d)):
            d[channel_i][:] = min_max_norm(d[channel_i])[:]
        return d, label
    d = min_max_norm(d)
    return d, label


def get_data(data_type, data_path, fn):
    if data_type == data_type_map['TIME_RANGE_DOPPLER_ANGLE_IMAGE']:
        rt = np.load(os.path.join(data_path, 'rt', fn))
        dt = np.load(os.path.join(data_path, 'dt', fn))
        at_h = np.load(os.path.join(data_path, 'at_h', fn))
        return rt, dt, at_h
    elif data_type == data_type_map['TIME_RANGE_DOPPLER_IMAGE']:
        rt = np.load(os.path.join(data_path, 'rt', fn))
        dt = np.load(os.path.join(data_path, 'dt', fn))
        return rt, dt
    elif data_type == data_type_map['TIME_RANGE_ANGLE_IMAGE']:
        rt = np.load(os.path.join(data_path, 'rt', fn))
        at_h = np.load(os.path.join(data_path, 'at_h', fn))
        return rt, at_h

    return np.load(os.path.join(data_path, fn))


def mk_dir(data_path):
    os.mkdir(os.path.join(data_path, 'rt')) if not os.path.exists(os.path.join(data_path, 'rt')) else print(
        'rf file exists')
    os.mkdir(os.path.join(data_path, 'dt')) if not os.path.exists(os.path.join(data_path, 'dt')) else print(
        'dt file exists')
    os.mkdir(os.path.join(data_path, 'at_h')) if not os.path.exists(os.path.join(data_path, 'at_h')) else print(
        'at_h file exists')
    os.mkdir(os.path.join(data_path, 'at_v')) if not os.path.exists(os.path.join(data_path, 'at_v')) else print(
        'at_v file exists')
    os.mkdir(os.path.join(data_path, 'at_d')) if not os.path.exists(os.path.join(data_path, 'at_d')) else print(
        'at_d file exists')
    os.mkdir(os.path.join(data_path, 'rai')) if not os.path.exists(os.path.join(data_path, 'rai')) else print(
        'rai file exists')
    os.mkdir(os.path.join(data_path, 'rdi')) if not os.path.exists(os.path.join(data_path, 'rdi')) else print(
        'rdi file exists')
    os.mkdir(os.path.join(data_path, 'rdi_complex')) if not os.path.exists(
        os.path.join(data_path, 'rdi_complex')) else print('rdi_complex file exists')


def random_flip(d, ges, ges_pair):
    if ges_pair is None:
        return d, ges
    if np.random.rand(1) > 0.5:
        d = d[::-1]
        ges = ges_pair[ges]
    return d, ges


def random_translation(datas, dis_trans_range, angle_trans_range):
    d_distance = random.choice(dis_trans_range)
    d_angle = random.choice(angle_trans_range)
    simple_shift(datas, d_distance, d_angle)
    return datas


def rand_radiated_power(datas, ratio_range):
    if np.random.rand(1) > 0.5:
        return datas
    if isinstance(ratio_range, list):
        ratio_index = np.random.choice(np.arange(len(ratio_range)))
        ratio = np.random.uniform(ratio_range[ratio_index][0], ratio_range[ratio_index][1])
    else:
        ratio = ratio_range
    return datas * ratio


def di_gesture_da(d, label, ratio_range, dis_trans_range, angle_trans_range, ges_pair, scale_range=(0.8, 1.2),
                  rotate_range=(-np.pi / 12, np.pi / 12), gap=None):
    if len(d.shape) == 4:
        for i in range(d.shape[1]):
            d[:, i] = random_translation(d[:, i], dis_trans_range, angle_trans_range)
    else:
        d = random_translation(d, dis_trans_range, angle_trans_range)
        d = random_geometric_features(d, scale_range, rotate_range)
    d = random_data_len_adjust_2(d, gap=gap)
    d, label = random_flip(d, label, ges_pair)
    d = min_max_norm(d)
    d = rand_radiated_power(d, ratio_range)
    return d, label


def diff_ges_da(d):
    d = min_max_norm(d)
    # d = random_erasing(d)
    return d


def rf_sdgr_da(d, dis_trans_range, angle_trans_range, scale_range=(0.8, 1.2), rotate_range=(-np.pi / 12, np.pi / 12),
               gap=None):
    if len(d.shape) == 4:
        for i in range(d.shape[1]):
            d[:, i] = random_translation(d[:, i], dis_trans_range, angle_trans_range)
    else:
        d = random_translation(d, dis_trans_range, angle_trans_range)
        d = random_geometric_features(d, scale_range, rotate_range)
    d = random_data_len_adjust_2(d, gap=gap)
    d = min_max_norm(d)
    return d


def rf_dual_da(d, ratio=None):
    # d = crop_rxi(d, is_rdi)
    d = random_rdi_speed(d, ratio)
    d = min_max_norm(d)
    return d


def mask_denoise_da(d, mask_size=2, num_mask=7, ratio=0.5):
    if random.random() >= ratio:
        return d
    H, W = d.shape

    # 随机选取掩蔽块数量
    n = random.randint(1, num_mask)

    for _ in range(n):
        # 在 H、W 上随机选一个起始点
        top = random.randint(0, max(0, H - mask_size))
        left = random.randint(0, max(0, W - mask_size))

        # 置零操作
        d[top:top + mask_size, left:left + mask_size] = 0

    return d


def time_doppler_da(d, doppler_scale_range, time_scale, time_translation):
    doppler_scale = torch.Tensor(np.random.rand(1)) * (doppler_scale_range[1] - doppler_scale_range[0]) + \
                    doppler_scale_range[0]

    affine_matrix = torch.tensor([[
        [1.0 / doppler_scale, 0, 0],  # 水平缩放
        [0, 1.0 / time_scale, 2 * time_translation / d.size(-2)],  # 垂直保持不变
    ]])
    d = d[None, None, :]
    grid = F.affine_grid(affine_matrix, size=d.size(), align_corners=False)
    d = F.grid_sample(d, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return torch.squeeze(d)


def time_ra_da(d, translation_range, time_scale, time_translation):
    translation = torch.tensor(np.random.choice(translation_range))

    affine_matrix = torch.tensor([[
        [1.0, 0, 2 * translation / d.size(-1)],  # 水平缩放
        [0, 1.0 / time_scale, 2 * time_translation / d.size(-2)],  # 垂直保持不变
    ]])
    d = d[None, None, :]
    grid = F.affine_grid(affine_matrix, size=d.size(), align_corners=False)
    d = F.grid_sample(d, grid, mode='bilinear', padding_mode='border', align_corners=False)

    return torch.squeeze(d)


def time_range_angle_doppler_da(d, r_trans_range, a_trans_range, d_scale_range, time_scale_range,
                                time_translation_range):
    # d = torch.from_numpy(d)
    rt, dt, at = torch.from_numpy(d[0]).type(torch.float32), torch.from_numpy(d[1]).type(
        torch.float32), torch.from_numpy(d[2]).type(torch.float32)
    time_scale = torch.Tensor(np.random.rand(1)) * (time_scale_range[1] - time_scale_range[0]) + time_scale_range[0]
    time_translation = torch.tensor(np.random.choice(time_translation_range))
    rt1 = time_ra_da(rt, translation_range=r_trans_range, time_scale=time_scale, time_translation=time_translation)
    at1 = time_ra_da(at, translation_range=a_trans_range, time_scale=time_scale, time_translation=time_translation)
    dt1 = time_doppler_da(dt, doppler_scale_range=d_scale_range, time_scale=time_scale,
                          time_translation=time_translation)
    # d = torch.cat((rt[None, :], at[None, :], dt[None, :]), dim=0)
    # d = d.numpy()

    return min_max_norm(rt1.numpy()), min_max_norm(dt1.numpy()), min_max_norm(at1.numpy())


def time_range_doppler_da(d, r_trans_range, d_scale_range, time_scale_range, time_translation_range):
    # d = torch.from_numpy(d)
    rt, dt = torch.from_numpy(d[0]).type(torch.float32), torch.from_numpy(d[1]).type(torch.float32)
    time_scale = torch.rand(1) * (time_scale_range[1] - time_scale_range[0]) + time_scale_range[0]
    time_translation = torch.tensor(np.random.choice(time_translation_range))
    rt = time_ra_da(rt, translation_range=r_trans_range, time_scale=time_scale, time_translation=time_translation)
    dt = time_doppler_da(dt, doppler_scale_range=d_scale_range, time_scale=time_scale,
                         time_translation=time_translation)
    # d = torch.cat((rt[None, :], at[None, :], dt[None, :]), dim=0)
    # d = d.numpy()

    return min_max_norm(rt.numpy()), min_max_norm(dt.numpy())


def to_tensor(d, label, data_type):
    if label is not None:
        label = torch.tensor(label)
    if data_type in (
            data_type_map['TIME_RANGE_DOPPLER_ANGLE_IMAGE'], data_type_map['TIME_RANGE_DOPPLER_IMAGE'],
            data_type_map['TIME_RANGE_ANGLE_IMAGE']):
        tensor_d = []
        for it in d:
            tensor_d.append(torch.from_numpy(it).type(torch.float32))
        return *tensor_d, label
    return torch.from_numpy(d).type(torch.float32), label


# class RadarDataset(Dataset):
#     def __init__(self, file_names, labels, transform=None, preprocessing=None, data_root=None, data_type=0,
#                  need_contrastive_sample=False):
#         if file_names is None:
#             return
#         self.len = len(file_names)
#         self.file_names = np.array(file_names)
#         self.labels = np.array(labels)
#         self.data_type = data_type
#         self.data_root = data_root
#         self.preprocessing = preprocessing
#         self.transform = transform
#         self.need_contrastive_sample = need_contrastive_sample
#
#     def __getitem__(self, index):
#         d = get_data(self.data_type, self.data_root, self.file_names[index])
#         d = self.preprocessing(d, self.data_type)
#         label = self.labels[index]
#         d_numpy, label = self.transform(d, label, self.data_type, self.file_names[index])
#         d, label = to_tensor(d_numpy, label, self.data_type)
#         if self.need_contrastive_sample:
#             d_erasing = random_fill(d_numpy, value=0, ratio=1)
#             d_fill = random_fill(d_numpy, value=[0.5, 1], ratio=1)
#             d_erasing, _ = to_tensor(d_erasing, None, self.data_type)
#             d_fill, _ = to_tensor(d_fill, None, self.data_type)
#             return d, d_erasing, d_fill, label
#         return d, label
#
#     def __len__(self):
#         return self.len

class RadarDataset(Dataset):
    def __init__(
        self,
        file_names,
        labels,
        transform=None,
        preprocessing=None,
        data_root=None,
        data_type=0,
        need_contrastive_sample=False,
        domain_ids=None,          # ✅ 新增：每个样本的域标签（list / np.array）
        default_domain_id=None,   # ✅ 新增：整份 dataset 共用一个域标签（比如某个 env）
    ):
        if file_names is None:
            return

        self.len = len(file_names)
        self.file_names = np.array(file_names)
        self.labels = np.array(labels)
        self.data_type = data_type
        self.data_root = data_root
        self.preprocessing = preprocessing
        self.transform = transform
        self.need_contrastive_sample = need_contrastive_sample

        # ===== 域标签相关 =====
        if domain_ids is not None:
            domain_ids = np.array(domain_ids)
            assert len(domain_ids) == self.len, "domain_ids 长度必须和 file_names 一致"
            self.domain_ids = domain_ids
            self.default_domain_id = None
        else:
            self.domain_ids = None
            self.default_domain_id = default_domain_id  # 可以是 int 或 None

    def __getitem__(self, index):
        # ===== 1. 读数据 & 预处理 =====
        d = get_data(self.data_type, self.data_root, self.file_names[index])
        d = self.preprocessing(d, self.data_type)
        label = self.labels[index]
        d_numpy, label = self.transform(d, label, self.data_type, self.file_names[index])
        d, label = to_tensor(d_numpy, label, self.data_type)

        # ===== 2. 取出域标签 domain_id =====
        if self.domain_ids is not None:
            domain_id = int(self.domain_ids[index])
        elif self.default_domain_id is not None:
            domain_id = int(self.default_domain_id)
        else:
            # 如果你希望强制有 domain，可以在这里 raise Error
            domain_id = 0  # 或者 raise RuntimeError("RadarDataset 未提供 domain_id")

        # ===== 3. 是否需要对比样本 =====
        if self.need_contrastive_sample:
            d_erasing = random_fill(d_numpy, value=0, ratio=1)
            d_fill = random_fill(d_numpy, value=[0.1, 0.8], ratio=1)
            d_erasing, _ = to_tensor(d_erasing, None, self.data_type)
            d_fill, _ = to_tensor(d_fill, None, self.data_type)

            # ✅ 对比学习 + 域对抗使用的返回：5 个元素
            return d, d_erasing, d_fill, domain_id, label

        # ✅ 普通分类 / 非对比训练仍然保持老接口不变
        return d, label

    def __len__(self):
        return self.len



class DataSpliter:
    def __init__(self, data_path, domain_num=None, in_channels=1):
        self.train_data_filenames = []
        self.train_label_list = []
        self.test_data_filenames = []
        self.test_label_list = []
        print('========加载文件缓存========')
        self.filenames_set = set(os.listdir(data_path))
        print('========文件缓存加载完毕========')
        self.domain_num = domain_num
        self.data_type = data_type_map['RANGE_ANGLE_IMAGE']
        self.ratio = (0.6, 0.8, 1)
        self.model_type = 0
        self.in_channels = in_channels
        self.need_contrastive_sample = False

    def set_model_type(self, model_type=0):
        self.model_type = model_type
        if model_type == 0:
            self.need_contrastive_sample = True

    def set_data_type(self, data_type='RANGE_ANGLE_IMAGE'):
        self.data_type = data_type_map[data_type]

    def set_ratio(self, ratio):
        self.ratio = ratio

    def get_domain_num(self, domain):
        return self.domain_num[domain]

    def get_class_num(self):
        pass

    def clear_cache(self):
        self.train_data_filenames.clear()
        self.train_label_list.clear()
        self.test_data_filenames.clear()
        self.test_label_list.clear()

    def combine_reduction(self, index):
        return sum([x for i, x in enumerate(self.train_data_filenames) if i <= index], []), \
               sum([x for i, x in enumerate(self.train_label_list) if i <= index], []), \
               sum([x for i, x in enumerate(self.train_data_filenames) if i > index], []), \
               sum([x for i, x in enumerate(self.train_label_list) if i > index], [])

    def combine(self, train_index=None, val_index=None, test_index=None, is_reduction=False, need_val=False,
                need_test=False):
        if is_reduction:
            return self.combine_reduction(index)
        if train_index is None and test_index is None and val_index is None and len(self.train_data_filenames) > 0:
            sample_label_zip = list(zip(self.train_data_filenames, self.train_label_list))
            random.shuffle(sample_label_zip)
            temp_data, temp_label = zip(*sample_label_zip)
            train_data_len = int(len(temp_data) * self.ratio[1])
            train_datas = temp_data[:train_data_len]
            train_labels = temp_label[:train_data_len]
            val_datas = temp_data[train_data_len:]
            val_labels = temp_label[train_data_len:]
            test_datas = self.test_data_filenames
            test_labels = self.test_label_list
        else:
            if test_index is not None:
                need_test = True
            temp_label = sum([x for i, x in enumerate(self.train_label_list) if i in train_index], [])
            temp_data = sum([x for i, x in enumerate(self.train_data_filenames) if i in train_index], [])
            test_datas = []
            test_labels = []
            if need_val:
                if val_index is None:
                    train_datas = []
                    train_labels = []
                    val_datas = []
                    val_labels = []
                    # test_datas = []
                    # test_labels = []
                    for i in train_index:
                        sample_label_zip = list(zip(self.train_data_filenames[i], self.train_label_list[i]))
                        random.shuffle(sample_label_zip)
                        temp_data, temp_label = zip(*sample_label_zip)
                        if need_test and test_index is None:
                            train_data_len = int(len(temp_data) * self.ratio[0])
                            val_data_len = int(len(temp_data) * self.ratio[1])
                            train_datas.extend(temp_data[:train_data_len])
                            train_labels.extend(temp_label[:train_data_len])
                            val_datas.extend(temp_data[train_data_len:val_data_len])
                            val_labels.extend(temp_label[train_data_len:val_data_len])
                            test_datas.extend(temp_data[val_data_len:])
                            test_labels.extend(temp_label[val_data_len:])
                        else:
                            train_data_len = int(len(temp_data) * self.ratio[1])
                            train_datas.extend(temp_data[:train_data_len])
                            train_labels.extend(temp_label[:train_data_len])
                            val_datas.extend(temp_data[train_data_len:])
                            val_labels.extend(temp_label[train_data_len:])
                else:
                    train_datas = temp_data
                    train_labels = temp_label
                    val_labels = sum([x for i, x in enumerate(self.train_label_list) if i in val_index], [])
                    val_datas = sum([x for i, x in enumerate(self.train_data_filenames) if i in val_index], [])

            else:
                train_datas = temp_data
                train_labels = temp_label
                val_datas = None
                val_labels = None

        if test_index is not None:
            test_datas = sum([x for i, x in enumerate(self.train_data_filenames) if i in test_index], [])
            test_labels = sum([x for i, x in enumerate(self.train_label_list) if i in test_index], [])

        return train_datas, train_labels, test_datas, test_labels, val_datas, val_labels

    def get_dataset(self, idx=None):
        return sum([x for i, x in enumerate(self.train_data_filenames) if i in idx], []), \
               sum([x for i, x in enumerate(self.train_label_list) if i in idx], [])

    def split_data(self, domain, train_index=None, val_index=None, test_index=None, need_val=False, need_test=False,
                   need_augmentation=False, is_reduction=False):
        pass


if __name__ == '__main__':
    vis = visdom.Visdom(port=6006, env='time da')
    data_path = '/root/autodl-tmp/dataset/rai_ges/spec_time'
    file = get_data(data_type_map['TIME_RANGE_DOPPLER_ANGLE_IMAGE'], data_path, '0_29_0_0_s6.npy')
    file_da = time_range_angle_doppler_da(file, r_trans_range=(-11, -9))
    for i, ts in enumerate(file):
        vis.heatmap(X=ts, win=f'before {i}', opts={'title': f'before {i}'})

    for i, ts in enumerate(file_da):
        vis.heatmap(X=ts, win=f'after {i}', opts={'title': f'after {i}'})
