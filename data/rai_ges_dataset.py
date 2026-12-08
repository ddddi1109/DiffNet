import os.path

from data.data_splitter import DataSpliter, data_type_map, data_normalization, get_data, di_gesture_da, rf_sdgr_da, \
    rf_dual_da, to_tensor, time_range_angle_doppler_da, time_range_doppler_da, RadarDataset, preprocessing_func, \
    mask_denoise_da, diff_ges_da
from utils import *

rai_root = '/homeb/dataset/rai'

time_range_angle_root = '/root/autodl-tmp/dataset/rai_ges/tf_data'

angle_trans_range = {-1: np.arange(-6, 7),
                     0: np.arange(-10, 11),
                     1: np.arange(-10, 11),
                     2: np.arange(-10, 11),
                     3: np.arange(-10, 2),
                     4: np.arange(-1, 11)}
distance_trans_range = {-1: np.arange(-6, 7),
                        0: np.arange(-1, 11),
                        1: np.arange(-10, 11),
                        2: np.arange(-10, 2),
                        3: np.arange(-10, 11),
                        4: np.arange(-10, 11)}

doppler_scale_range = (0.6, 1.4)
time_scale_range = (0.6, 1.4)
time_trans_range = np.arange(-10, 11)

rai_data_path_map = {
    data_type_map['RANGE_ANGLE_IMAGE']:'/homeb/dataset/rai',
    data_type_map['TIME_RANGE_ANGLE_IMAGE']: '/root/autodl-tmp/dataset/rai_ges/spec_time',
    data_type_map['COMPLEX_RANGE_DOPPLER']: '/root/autodl-tmp/dataset/rai_ges/rdi_complex',
    data_type_map['SINGLE_RANGE_DOPPLER']: '/root/autodl-tmp/dataset/rai_ges/rdi',
    data_type_map['CROPPED_RANGE_DOPPLER_IMAGER']: '/root/autodl-tmp/dataset/rai_ges/rdi',
    data_type_map['TIME_RANGE_DOPPLER_IMAGE']: '/root/autodl-tmp/dataset/rai_ges/spec_time',
    data_type_map['CROPPED_RANGE_ANGLE_IMAGER']: '/homeb/dataset/rai',
    data_type_map['TIME_RANGE_DOPPLER_ANGLE_IMAGE']: '/root/autodl-tmp/dataset/spect_time/spec_time',
}

angle_amp_ratio = {
    0: [(0.4, 1), (0.2, 0.8)],
    1: [(0.4, 1), (0.2, 0.8)],
    2: [(0.4, 1), (0.2, 0.8)],
    3: 1,
    4: 1,
    -1: 1
}

ges_pair = {
    0: 0,
    1: 1,
    2: 4,
    3: 5,
    4: 2,
    5: 3
}


def get_pos(inf):
    inf = inf.split('_')
    pos = int(inf[2])
    return pos


def di_gesture_da_rai_ges(d, label, data_type, inf=None):
    pos = get_pos(inf)
    d, label = di_gesture_da(d, label, angle_amp_ratio[pos], distance_trans_range[pos], angle_trans_range[pos],
                             ges_pair)
    return d, label


def rf_sdgr_da_rai_ges(d, label, data_type, inf=None):
    pos = get_pos(inf)
    d = rf_sdgr_da(d, distance_trans_range[pos], angle_trans_range[pos])
    return d, label


def diff_ges_da_rai_ges(d, label, data_type, inf=None):
    d = diff_ges_da(d)
    return d, label


def rf_dual_da_rai_ges(d, label, data_type, inf=None):
    d = rf_dual_da(d, None)
    return d, label


def get_random_gesture(d):
    np.random.shuffle(d)


def time_range_angle_doppler_da_rai_ges(d, label, data_type, inf=None):
    pos = get_pos(inf)
    d = time_range_angle_doppler_da(d, distance_trans_range[pos], angle_trans_range[pos],
                                    doppler_scale_range, time_scale_range, time_trans_range)
    return d, label


def time_range_doppler_da_rai_ges(d, label, data_type, inf=None):
    pos = get_pos(inf)
    d = time_range_doppler_da(d, distance_trans_range[pos], doppler_scale_range, time_scale_range,
                              time_trans_range)
    return d, label


def mask_denoise_da_rai_ges(d, label, data_type, inf=None):
    rt, label = data_normalization(d[0], label, data_type)
    rt = mask_denoise_da(rt)
    return (rt, d[1], d[2]), label


data_augmentation = {
    0: rf_sdgr_da_rai_ges,
    1: di_gesture_da_rai_ges,
    2: di_gesture_da_rai_ges,
    3: data_normalization,
    4: rf_dual_da_rai_ges,
    5: rf_sdgr_da_rai_ges,
    6: diff_ges_da_rai_ges,
    7: data_normalization,
    8: time_range_doppler_da_rai_ges,
    9: data_normalization,
    10: data_normalization
}


def split_radar_raw(raw_data_path=r'G:\gesture\radar_raw', data_path=r'I:\dataset\rai_ges', batch_size=66 * 1,
                    patch_size=66):
    filename_format = 'user{user}_env{env}_loc{loc}_ges{ges}.npy'
    vis = visdom.Visdom(port=8008, env='test')
    for u in range(30):
        for e in range(9):
            for p in range(5):
                for g in range(6):
                    raw_filename = filename_format.format(user=u, env=e, loc=p, ges=g)
                    raw_filename = os.path.join(raw_data_path, raw_filename)
                    if not os.path.exists(raw_filename):
                        continue
                    # (data_len, range_bin, doppler_bin, rx, tx, real_imag)
                    radar_raw = np.load(raw_filename)
                    rai = []
                    rdi = []
                    rdi_complex = []
                    at_h = []
                    at_v = []
                    at_d = []
                    rt = []
                    dt = []
                    i = 0
                    while i < len(radar_raw):
                        # (data_len, range_bin, doppler_bin, rx, tx)
                        radar_complex = radar_raw[i: i + batch_size, :, :, :, :, 0] + 1j * radar_raw[i: i + batch_size,
                                                                                           :, :, :, :, 1]
                        radar_complex = np.transpose(radar_complex, (0, 1, 2, 4, 3))

                        rai_patch, rdi_patch, rdi_complex_patch, at_h_patch, at_v_patch, at_d_patch, rt_patch, dt_patch = get_radar_images(
                            None, radar_complex)
                        rai.append(rai_patch)
                        rdi.append(rdi_patch)
                        rdi_complex.append(rdi_complex_patch)
                        rt.append(rt_patch)
                        dt.append(dt_patch)
                        at_h.append(at_h_patch)
                        at_v.append(at_v_patch)
                        at_d.append(at_d_patch)

                        i += batch_size

                    rai = np.concatenate(rai, axis=0)
                    rdi = np.concatenate(rdi, axis=0)
                    rdi_complex = np.concatenate(rdi_complex, axis=0)
                    rt = np.concatenate(rt, axis=0)
                    dt = np.concatenate(dt, axis=0)
                    at_h = np.concatenate(at_h, axis=0)
                    at_v = np.concatenate(at_v, axis=0)
                    at_d = np.concatenate(at_d, axis=0)

                    # rs_rdi = np.zeros_like(rdi)
                    rs_rdi = np.concatenate([rdi[:, :, :16 - 3], rdi[:, :, 16 + 4:]], axis=-1)
                    # rs_rdi[:, :, 16 - 3: 16 + 4] = 0
                    bk = np.mean(rs_rdi)
                    bk_std = np.std(rs_rdi)

                    s_i = 0
                    p_i = patch_size
                    while p_i < len(rdi):
                        seg = rdi[p_i: p_i + patch_size]
                        seg_idx = get_dynamic_frames(vis, rs_rdi[p_i: p_i + patch_size], bk, bk_std, dp_factor=3)
                        if seg_idx is not None:
                            rai_sample = rai[p_i: p_i + patch_size][seg_idx[0]:seg_idx[1] + 1]
                            rdi_sample = seg[seg_idx[0]:seg_idx[1] + 1]
                            rai_complex_sample = rdi_complex[p_i: p_i + patch_size][seg_idx[0]:seg_idx[1] + 1]
                            filename = f'{g}_{u}_{p}_{e}_s{s_i}.npy'
                            print(f'{filename} saved, sample_len={seg_idx[1] - seg_idx[0]}')
                            s_i += 1
                            np.save(os.path.join(data_path, 'rt', filename), rt[p_i: p_i + patch_size])
                            np.save(os.path.join(data_path, 'dt', filename), dt[p_i: p_i + patch_size])
                            np.save(os.path.join(data_path, 'at_h', filename), at_h[p_i: p_i + patch_size])
                            np.save(os.path.join(data_path, 'at_v', filename), at_v[p_i: p_i + patch_size])
                            np.save(os.path.join(data_path, 'at_d', filename), at_d[p_i: p_i + patch_size])
                            np.save(os.path.join(data_path, 'rai', filename), rai_sample)
                            np.save(os.path.join(data_path, 'rdi', filename), rdi_sample)
                            np.save(os.path.join(data_path, 'rdi_complex', filename), rai_complex_sample)

                        p_i += patch_size

                    '''
                    for i, frame in enumerate(rai):
                        vis.heatmap(frame, win='rai', opts={
                            'title': f'rai frame{i}'
                        })
                        vis.heatmap(rdi[i], win='rdi', opts={
                            'title': f'rdi frame{i}'
                        })
                        time.sleep(0.075)

                    '''


class RAIGesDataSplitter(DataSpliter):
    def __init__(self, data_path=rai_root, filter_ges=None, allowed_users=None, allowed_envs=None,
                 return_environment_id=False):
        self.gestures = np.array(['0', '1', '2', '3', '4', '5'])
        self.envs = [str(i) for i in range(9)]
        self.participants = [str(i) for i in range(30)]
        self.locations = ['0', '1', '2', '3', '4']
        self.filter_ges = None

        self.allowed_users = (
            None if allowed_users is None
            else set(int(x) for x in allowed_users)
        )
        self.allowed_envs = (
            None if allowed_envs is None
            else set(int(x) for x in allowed_envs)
        )
        # Disabled by default so older training scripts keep receiving
        # (x, x_erasing, x_fill, domain_id, label).
        self.return_environment_id = bool(return_environment_id)

        if filter_ges is not None:
            self.gestures = self.gestures[self.gestures != filter_ges]
            self.gestures = np.concatenate((self.gestures, np.array(filter_ges)))
            self.filter_ges = [int(i) for i in filter_ges]

        super(RAIGesDataSplitter, self).__init__(data_path=data_path, domain_num=(
            5, len(self.envs), len(self.locations), len(self.participants), 0), in_channels=1)
        self.file_format = '{ges}_{user}_{position}_{env}_s{sample}.npy'
        self.pre_domain = -1
        self.od_for_train = [[0], [1], [0, 6, 7]]

    def set_return_environment_id(self, enabled=True):
        self.return_environment_id = bool(enabled)

    # 根据训练入口传入的 domain，从文件名解析域对比标签。
    def parse_domain_from_path(self, path: str, domain: int = 1) -> int:
        """
        RAI-Ges 文件名格式：
            '{ges}_{user}_{position}_{env}_s{sample}.npy'
             0      1        2          3      4

        domain == 0: 随机划分没有物理域，兼容旧行为使用 env
        domain == 1: 环境域 env      -> parts[3]
        domain == 2: 位置域 position -> parts[2]
        domain == 3: 用户域 user     -> parts[1]
        """
        stem = os.path.splitext(os.path.basename(path))[0]
        parts = stem.split('_')
        if len(parts) < 4:
            raise ValueError(f"文件名格式不符合约定: {path}")
        domain_to_part_index = {
            0: 3,
            1: 3,
            2: 2,
            3: 1,
        }
        if domain not in domain_to_part_index:
            raise ValueError(f"不支持的 domain={domain}，应为 0/1/2/3")
        return int(parts[domain_to_part_index[domain]])




    def get_class_num(self):
        return len(self.gestures) if self.filter_ges is None else len(self.gestures) - len(self.filter_ges)

    # 增：根据当前 domain 类型，从文件名解析域标签
    # def _get_domain_ids_from_filenames(self, file_names, domain):
    #     """
    #     RAI-Ges 文件名格式：
    #         '{ges}_{user}_{position}_{env}_s{sample}.npy'
    #          0      1        2          3      4
    #
    #     - domain == 1: 用 env 做域标签 -> parts[3]
    #     - domain == 2: 用位置 position 做域标签 -> parts[2]
    #     - domain == 3: 用 user 做域标签 -> parts[1]
    #     其它 domain 不做域对抗，直接返回 None
    #     """
    #     if file_names is None:
    #         return None
    #
    #     if domain == 1:  # 环境跨域
    #         idx = 3
    #     elif domain == 2:  # 位置跨域
    #         idx = 2
    #     elif domain == 3:  # 用户跨域
    #         idx = 1
    #     else:
    #         return None
    #
    #     dom_ids = []
    #     for fn in file_names:
    #         # 去掉扩展名再 split，稳一点
    #         stem = os.path.splitext(fn)[0]
    #         parts = stem.split('_')
    #         if len(parts) <= idx:
    #             raise ValueError(f"文件名格式不符合约定: {fn}")
    #         dom_ids.append(int(parts[idx]))
    #     return dom_ids

    def _get_domain_ids_from_filenames(self, file_names, domain=None):
        """
        根据 domain 解析域对比标签；domain 未指定时兼容旧行为使用环境域。
        file_names: 一维 list[str]，每个元素是一个样本文件名
        返回：每个样本的 env_id list[int]
        """
        if file_names is None:
            return None
        if domain is None or domain == -1:
            domain = 1

        dom_ids = []
        for fn in file_names:
            dom_ids.append(self.parse_domain_from_path(fn, domain=domain))
        return dom_ids

    def _get_environment_ids_from_filenames(self, file_names):
        """始终解析样本自己的物理环境编号，与数据划分 domain 无关。"""
        return self._get_domain_ids_from_filenames(file_names, domain=1)

    # def get_dataset(self, idx=None):
    #     datas = super().get_dataset(idx)
    #     return RAIGes(datas[0], datas[1], data_normalization, data_type=self.data_type, filter_ges=self.filter_ges,
    #                   preprocessing=preprocessing_func[self.model_type],
    #                   need_contrastive_sample=self.need_contrastive_sample)


    def get_dataset(self, idx=None):
        datas = super().get_dataset(idx)

        # 只有在对比学习模型 (model_type==0) 时才需要域标签
        dom_ids = None
        environment_ids = None
        if self.need_contrastive_sample:
            dom_ids = self._get_domain_ids_from_filenames(datas[0], self.pre_domain)
            if self.return_environment_id:
                environment_ids = self._get_environment_ids_from_filenames(datas[0])

        return RAIGes(
            datas[0],
            datas[1],
            data_normalization,
            data_type=self.data_type,
            filter_ges=self.filter_ges,
            preprocessing=preprocessing_func[self.model_type],
            need_contrastive_sample=self.need_contrastive_sample,
            domain_ids=dom_ids,
            environment_ids=environment_ids,
            return_environment_id=self.return_environment_id,
        )
#20260811修改
    def split_data(self, domain, train_index=None, val_index=None, test_index=None, need_val=False, need_test=False,
                   need_augmentation=True, is_reduction=False):
        if self.pre_domain != domain:
            self.clear_cache()
            self.pre_domain = domain

        domain_index = [0, 0, 0, 0]
        domain_num = self.domain_num[domain]
        if len(self.train_data_filenames) == 0:
            for i in range(domain_num):
                self.train_data_filenames.append([])
                self.train_label_list.append([])
            if domain == 0:
                for g_i, g in enumerate(self.gestures):
                    for e in self.envs:
                        for p in self.locations:
                            for u_i, u in enumerate(self.participants):
                                index = 0
                                filename = self.file_format.format(ges=g, user=u, position=p, env=e, sample=index)
                                temp_data = []
                                temp_label = []
                                while filename in self.filenames_set:
                                    temp_data.append(filename)
                                    temp_label.append(g_i)
                                    index += 1
                                    filename = self.file_format.format(ges=g, user=u, position=p, env=e, sample=index)
                                if len(temp_data) == 0:
                                    continue
                                size = len(temp_data) // len(self.train_data_filenames)
                                size = size if size > 0 else 1
                                random.shuffle(temp_data)
                                j = 0
                                for i in range(0, len(temp_data), size):
                                    if j == len(self.train_data_filenames) - 1:
                                        self.train_data_filenames[j].extend(temp_data[i:])
                                        self.train_label_list[j].extend(temp_label[i:])
                                        break
                                    else:
                                        self.train_data_filenames[j].extend(temp_data[i:i + size])
                                        self.train_label_list[j].extend(temp_label[i:i + size])
                                    j += 1
            elif domain == 1 or domain == 2 or domain == 3:
                for g_i, g in enumerate(self.gestures):
                    for e_i, e in enumerate(self.envs):
                        # 只使用指定环境
                        if (self.allowed_envs is not None
                                and e_i not in self.allowed_envs):
                            continue
                        # 没有显式指定环境时，保留原来的domain=2行为
                        if (
                                domain == 2
                                and self.allowed_envs is None
                                and e_i >= 5
                        ):
                            continue
                        domain_index[1] = e_i
                        for p_i, p in enumerate(self.locations):
                            domain_index[2] = p_i
                            for u_i, u in enumerate(self.participants):
                                # 只使用指定用户
                                if (
                                        self.allowed_users is not None
                                        and u_i not in self.allowed_users
                                ):
                                    continue
                                domain_index[3] = u_i

                                index = 0
                                filename = self.file_format.format(ges=g, user=u, position=p, env=e, sample=index)
                                while filename in self.filenames_set:
                                    self.train_data_filenames[domain_index[domain]].append(filename)
                                    self.train_label_list[domain_index[domain]].append(g_i)
                                    index += 1
                                    filename = self.file_format.format(ges=g, user=u, position=p, env=e, sample=index)
            else:
                # 'rai_{ges}_{user}_{position}_{env}_s{sample}.npy'
                for filename in self.filenames_set:
                    if not filename.endswith('.npy'):
                        continue
                    values = filename.split('_')
                    act = int(values[1])
                    cur_user_idx = int(values[2])
                    cur_env_idx = int(values[4])
                    cur_loc_idx = int(values[3])
                    if cur_env_idx in self.od_for_train[0] \
                            and cur_loc_idx in self.od_for_train[1] \
                            and cur_user_idx in self.od_for_train[-1]:
                        self.train_data_filenames.append(filename)
                        self.train_label_list.append(act)
                    else:
                        self.test_data_filenames.append(filename)
                        self.test_label_list.append(act)

        datas = super().combine(train_index, val_index, test_index, is_reduction, need_val, need_test)

        # ★ 如果在用 ContrastiveDiffGes（model_type==0），就为每个样本解析域标签
        if self.need_contrastive_sample:
            train_dom_ids = self._get_domain_ids_from_filenames(datas[0], domain)
            test_dom_ids = self._get_domain_ids_from_filenames(datas[2], domain)
            val_dom_ids = self._get_domain_ids_from_filenames(datas[4], domain)
        else:
            train_dom_ids = test_dom_ids = val_dom_ids = None

        if self.need_contrastive_sample and self.return_environment_id:
            train_environment_ids = self._get_environment_ids_from_filenames(datas[0])
            test_environment_ids = self._get_environment_ids_from_filenames(datas[2])
            val_environment_ids = self._get_environment_ids_from_filenames(datas[4])
        else:
            train_environment_ids = test_environment_ids = val_environment_ids = None

        return RAIGes(
            datas[0], datas[1],
            data_augmentation[self.model_type] if need_augmentation else data_normalization,
            preprocessing=preprocessing_func[self.model_type],
            need_contrastive_sample=self.need_contrastive_sample,
            data_type=self.data_type,
            filter_ges=self.filter_ges,
            retain_fg=False,
            domain_ids=train_dom_ids,
            environment_ids=train_environment_ids,
            return_environment_id=self.return_environment_id,
        ), RAIGes(
            datas[2], datas[3],
            data_normalization,
            data_type=self.data_type,
            filter_ges=self.filter_ges,
            need_contrastive_sample=self.need_contrastive_sample,
            preprocessing=preprocessing_func[self.model_type],
            domain_ids=test_dom_ids,
            environment_ids=test_environment_ids,
            return_environment_id=self.return_environment_id,
        ), RAIGes(
            datas[4], datas[5],
            data_normalization,
            data_type=self.data_type,
            filter_ges=self.filter_ges,
            need_contrastive_sample=self.need_contrastive_sample,
            preprocessing=preprocessing_func[self.model_type],
            domain_ids=val_dom_ids,
            environment_ids=val_environment_ids,
            return_environment_id=self.return_environment_id,
        )

    ##random82
    def split_data_random82(self, domain, train_index=None, val_index=None, test_index=None, need_val=False, need_test=False,
                   need_augmentation=True, is_reduction=False):
        if self.pre_domain != domain:
            self.clear_cache()
            self.pre_domain = domain

        domain_index = [0, 0, 0, 0]
        domain_num = self.domain_num[domain]

        if len(self.train_data_filenames) == 0:
            for i in range(domain_num):
                self.train_data_filenames.append([])
                self.train_label_list.append([])

            if domain == 0:
                for g_i, g in enumerate(self.gestures):
                    for e in self.envs:
                        for p in self.locations:
                            for u_i, u in enumerate(self.participants):
                                index = 0
                                filename = self.file_format.format(ges=g, user=u, position=p, env=e, sample=index)
                                temp_data = []
                                temp_label = []
                                while filename in self.filenames_set:
                                    temp_data.append(filename)
                                    temp_label.append(g_i)
                                    index += 1
                                    filename = self.file_format.format(ges=g, user=u, position=p, env=e, sample=index)
                                if len(temp_data) == 0:
                                    continue

                                size = len(temp_data) // len(self.train_data_filenames)
                                size = size if size > 0 else 1
                                random.shuffle(temp_data)

                                j = 0
                                for i in range(0, len(temp_data), size):
                                    if j == len(self.train_data_filenames) - 1:
                                        self.train_data_filenames[j].extend(temp_data[i:])
                                        self.train_label_list[j].extend(temp_label[i:])
                                        break
                                    else:
                                        self.train_data_filenames[j].extend(temp_data[i:i + size])
                                        self.train_label_list[j].extend(temp_label[i:i + size])
                                    j += 1

            elif domain == 1 or domain == 2 or domain == 3:
                for g_i, g in enumerate(self.gestures):
                    for e_i, e in enumerate(self.envs):
                        domain_index[1] = e_i
                        for p_i, p in enumerate(self.locations):
                            domain_index[2] = p_i
                            for u_i, u in enumerate(self.participants):
                                domain_index[3] = u_i
                                if domain == 2 and e_i >= 5:
                                    continue

                                index = 0
                                filename = self.file_format.format(ges=g, user=u, position=p, env=e, sample=index)
                                while filename in self.filenames_set:
                                    self.train_data_filenames[domain_index[domain]].append(filename)
                                    self.train_label_list[domain_index[domain]].append(g_i)
                                    index += 1
                                    filename = self.file_format.format(ges=g, user=u, position=p, env=e, sample=index)

            else:
                # 'rai_{ges}_{user}_{position}_{env}_s{sample}.npy'
                for filename in self.filenames_set:
                    if not filename.endswith('.npy'):
                        continue
                    values = filename.split('_')
                    act = int(values[1])
                    cur_user_idx = int(values[2])
                    cur_env_idx = int(values[4])
                    cur_loc_idx = int(values[3])

                    if cur_env_idx in self.od_for_train[0] \
                            and cur_loc_idx in self.od_for_train[1] \
                            and cur_user_idx in self.od_for_train[-1]:
                        self.train_data_filenames.append(filename)
                        self.train_label_list.append(act)
                    else:
                        self.test_data_filenames.append(filename)
                        self.test_label_list.append(act)

        datas = super().combine(train_index, val_index, test_index, is_reduction, need_val, need_test)

        def _flatten_xy(file_names, labels):
            if file_names is None or labels is None:
                return None, None

            file_names = list(file_names)
            labels = list(labels)

            if len(file_names) == 0:
                return [], []

            # 已经是一维 [fn1, fn2, ...]
            if not isinstance(file_names[0], (list, tuple)):
                return file_names, labels

            flat_files = []
            flat_labels = []
            for fs, ls in zip(file_names, labels):
                if isinstance(fs, (list, tuple)):
                    flat_files.extend(fs)
                else:
                    flat_files.append(fs)

                if isinstance(ls, (list, tuple)):
                    flat_labels.extend(ls)
                else:
                    flat_labels.append(ls)

            return flat_files, flat_labels

        train_files, train_labels = _flatten_xy(datas[0], datas[1])
        test_files, test_labels = _flatten_xy(datas[2], datas[3])
        val_files, val_labels = _flatten_xy(datas[4], datas[5])

        # 只有在对比学习模型（model_type == 0）时才需要域标签
        if self.need_contrastive_sample:
            train_dom_ids = self._get_domain_ids_from_filenames(train_files, domain)
            test_dom_ids = self._get_domain_ids_from_filenames(test_files, domain)
            val_dom_ids = self._get_domain_ids_from_filenames(val_files, domain)
        else:
            train_dom_ids = None
            test_dom_ids = None
            val_dom_ids = None

        if self.need_contrastive_sample and self.return_environment_id:
            train_environment_ids = self._get_environment_ids_from_filenames(train_files)
            test_environment_ids = self._get_environment_ids_from_filenames(test_files)
            val_environment_ids = self._get_environment_ids_from_filenames(val_files)
        else:
            train_environment_ids = test_environment_ids = val_environment_ids = None

        train_set = RAIGes(
            train_files,
            train_labels,
            data_augmentation[self.model_type] if need_augmentation else data_normalization,
            preprocessing=preprocessing_func[self.model_type],
            need_contrastive_sample=self.need_contrastive_sample,
            data_type=self.data_type,
            filter_ges=self.filter_ges,
            retain_fg=False,
            domain_ids=train_dom_ids,
            environment_ids=train_environment_ids,
            return_environment_id=self.return_environment_id,
        )

        test_set = RAIGes(
            test_files,
            test_labels,
            data_normalization,
            data_type=self.data_type,
            filter_ges=self.filter_ges,
            need_contrastive_sample=self.need_contrastive_sample,
            preprocessing=preprocessing_func[self.model_type],
            domain_ids=test_dom_ids,
            environment_ids=test_environment_ids,
            return_environment_id=self.return_environment_id,
        )

        val_set = RAIGes(
            val_files,
            val_labels,
            data_normalization,
            data_type=self.data_type,
            filter_ges=self.filter_ges,
            need_contrastive_sample=self.need_contrastive_sample,
            preprocessing=preprocessing_func[self.model_type],
            domain_ids=val_dom_ids,
            environment_ids=val_environment_ids,
            return_environment_id=self.return_environment_id,
        )

        return train_set, test_set, val_set

    def _parse_sample_info(self, filename):
        """
        解析文件名: '{ges}_{user}_{position}_{env}_s{sample}.npy'
        返回 dict，字段均为 int。
        """
        stem = os.path.splitext(os.path.basename(filename))[0]
        parts = stem.split('_')
        if len(parts) < 5:
            raise ValueError(f"文件名格式不符合约定: {filename}")
        return {
            'gesture': int(parts[0]),
            'user': int(parts[1]),
            'position': int(parts[2]),
            'env': int(parts[3]),
            'sample': int(parts[4][1:]) if parts[4].startswith('s') else int(parts[4]),
        }

    def _normalize_user_ids(self, user_ids, user_ids_are_one_based=False):
        """
        当前代码内部用户编号是 0-29。
        若外部传的是 1-30，则设置 user_ids_are_one_based=True 自动转成 0-29。
        """
        if user_ids is None:
            return None

        normalized = sorted({int(u) - 1 if user_ids_are_one_based else int(u) for u in user_ids})
        for u in normalized:
            if u < 0 or u >= len(self.participants):
                raise ValueError(f"用户编号越界: {u}，当前代码用户编号范围是 0-29")
        return normalized

    def _build_raiges_dataset(self, file_names, labels, need_augmentation=False, retain_fg=False,
                              domain=1):
        """
        根据文件名和标签直接构建 RAIGes 数据集。
        """
        if file_names is None:
            file_names = []
        if labels is None:
            labels = []

        domain_ids = None
        environment_ids = None
        if self.need_contrastive_sample:
            domain_ids = self._get_domain_ids_from_filenames(file_names, domain=domain)
            if self.return_environment_id:
                environment_ids = self._get_environment_ids_from_filenames(file_names)

        transform = data_augmentation[self.model_type] if need_augmentation else data_normalization

        return RAIGes(
            file_names,
            labels,
            transform,
            preprocessing=preprocessing_func[self.model_type],
            need_contrastive_sample=self.need_contrastive_sample,
            data_type=self.data_type,
            filter_ges=self.filter_ges,
            retain_fg=retain_fg,
            domain_ids=domain_ids,
            environment_ids=environment_ids,
            return_environment_id=self.return_environment_id,
        )

    def split_cross_user_cross_env(
            self,
            selected_test_users=None,
            num_test_users=7,
            user_ids_are_one_based=False,
            random_seed=None,
            heldout_train_envs=(5, 6, 7, 8),
            eval_envs=(2, 3, 4, 5, 6, 7, 8),
            need_augmentation=True,
    ):
        """
        按你的实验要求做“两层划分（跨用户 + 跨干扰）”。

        第一层（跨用户）
        ----------------
        - 候选测试用户: 代码编号 10-24（如果按自然编号就是 11-25）
        - 固定训练用户: 代码编号 0-9 和 25-29（自然编号 1-10 和 26-30）
        - 从候选测试用户中选 7 个做测试；剩下 8 个并入训练

        第二层（跨干扰 / 跨环境）
        ------------------------
        - 对 heldout_train_envs 中的每个 env，构造一次训练集：
          训练集 = 第一层训练用户 且 env != 当前 heldout_env
        - 测试集固定来自第一层测试用户，并且对 eval_envs 中每个 env
          单独构造一个测试集，方便统计“每一种环境域”的测试结果

        参数
        ----
        selected_test_users:
            显式指定第一层的 7 个测试用户。
            默认使用当前代码的 0-based 编号（10-24 对应自然编号 11-25）。
            若传 1-based 自然编号，请把 user_ids_are_one_based=True。
        num_test_users:
            当 selected_test_users=None 时，从候选用户中随机抽取多少个测试用户。
        user_ids_are_one_based:
            传入的用户编号是否是自然编号 1-30。
        random_seed:
            当 selected_test_users=None 时，用于随机抽样测试用户的随机种子。
        heldout_train_envs:
            训练时依次去掉的环境域。默认 (5, 6, 7, 8)。
        eval_envs:
            需要分别评测的测试环境域。默认 (2, 3, 4, 5, 6, 7, 8)。
        need_augmentation:
            训练集是否使用现有的数据增强。

        返回
        ----
        splits: dict
            结构如下：
            {
                heldout_env: {
                    'train': RAIGes(...),
                    'test_by_env': {
                        env_id: RAIGes(...),
                        ...
                    },
                    'meta': {...}
                },
                ...
            }

        split_info: dict
            第一层和第二层划分的元信息，便于打印、记录实验配置。
        """
        candidate_test_users = list(range(10, 25))
        fixed_train_users = list(range(0, 10)) + list(range(25, 30))

        heldout_train_envs = [int(e) for e in heldout_train_envs]
        eval_envs = [int(e) for e in eval_envs]

        if selected_test_users is None:
            rng = random.Random(random_seed)
            selected_test_users = sorted(rng.sample(candidate_test_users, num_test_users))
        else:
            selected_test_users = self._normalize_user_ids(
                selected_test_users,
                user_ids_are_one_based=user_ids_are_one_based,
            )
            invalid_users = sorted(set(selected_test_users) - set(candidate_test_users))
            if invalid_users:
                raise ValueError(
                    f"selected_test_users 必须来自代码编号 10-24（自然编号 11-25），当前非法用户: {invalid_users}"
                )
            if len(selected_test_users) != num_test_users:
                raise ValueError(
                    f"selected_test_users 数量应为 {num_test_users}，当前为 {len(selected_test_users)}"
                )

        candidate_test_user_set = set(candidate_test_users)
        test_user_set = set(selected_test_users)
        remaining_candidate_train_users = sorted(candidate_test_user_set - test_user_set)
        train_users = sorted(set(fixed_train_users) | set(remaining_candidate_train_users))
        train_user_set = set(train_users)

        gesture_to_label = {int(g): idx for idx, g in enumerate(self.gestures)}
        all_files = sorted(fn for fn in self.filenames_set if fn.endswith('.npy'))

        # 第一层先按用户划分好，后续第二层直接在此基础上按 env 继续筛
        first_layer_train_samples = []
        first_layer_train_labels = []
        first_layer_test_samples = []
        first_layer_test_labels = []

        for fn in all_files:
            info = self._parse_sample_info(fn)
            gesture = info['gesture']
            user = info['user']
            if gesture not in gesture_to_label:
                continue
            label = gesture_to_label[gesture]

            if user in train_user_set:
                first_layer_train_samples.append(fn)
                first_layer_train_labels.append(label)
            elif user in test_user_set:
                first_layer_test_samples.append(fn)
                first_layer_test_labels.append(label)

        splits = {}
        split_info = {
            'test_users': selected_test_users,
            'train_users': train_users,
            'fixed_train_users': fixed_train_users,
            'remaining_candidate_train_users': remaining_candidate_train_users,
            'heldout_train_envs': heldout_train_envs,
            'eval_envs': eval_envs,
            'first_layer_train_sample_num': len(first_layer_train_samples),
            'first_layer_test_sample_num': len(first_layer_test_samples),
        }

        # 第二层：对 5-8 依次做“去掉一个环境不参与训练”
        for heldout_env in heldout_train_envs:
            train_files = []
            train_labels = []
            test_by_env_files = {env: [] for env in eval_envs}
            test_by_env_labels = {env: [] for env in eval_envs}

            for fn, label in zip(first_layer_train_samples, first_layer_train_labels):
                info = self._parse_sample_info(fn)
                if info['env'] == heldout_env:
                    continue
                train_files.append(fn)
                train_labels.append(label)

            for fn, label in zip(first_layer_test_samples, first_layer_test_labels):
                info = self._parse_sample_info(fn)
                env = info['env']
                if env not in test_by_env_files:
                    continue
                test_by_env_files[env].append(fn)
                test_by_env_labels[env].append(label)

            train_set = self._build_raiges_dataset(
                train_files,
                train_labels,
                need_augmentation=need_augmentation,
                retain_fg=False,
            )

            test_by_env = {}
            test_counts = {}
            for env in eval_envs:
                test_dataset = self._build_raiges_dataset(
                    test_by_env_files[env],
                    test_by_env_labels[env],
                    need_augmentation=False,
                    retain_fg=True,
                )
                test_by_env[env] = test_dataset
                test_counts[env] = len(test_by_env_files[env])

            splits[heldout_env] = {
                'train': train_set,
                'test_by_env': test_by_env,
                'meta': {
                    'heldout_env': heldout_env,
                    'train_users': train_users,
                    'test_users': selected_test_users,
                    'train_sample_num': len(train_files),
                    'test_sample_num_by_env': test_counts,
                }
            }

        return splits, split_info

    def split_cross_user_cross_env_default(
            self,
            selected_test_users=None,
            user_ids_are_one_based=False,
            random_seed=None,
            need_augmentation=True,
    ):
        """
        你的实验默认配置快捷入口：
        - 第一层：1-10, 26-30 永远训练；11-25 中选 7 个测试（代码内部对应 0-based）
        - 第二层：训练依次去掉 env 5/6/7/8 中的一个；测试按 env 2-8 分别返回
        """
        return self.split_cross_user_cross_env(
            selected_test_users=selected_test_users,
            num_test_users=7,
            user_ids_are_one_based=user_ids_are_one_based,
            random_seed=random_seed,
            heldout_train_envs=(5, 6, 7, 8),
            eval_envs=(2, 3, 4, 5, 6, 7, 8),
            need_augmentation=need_augmentation,
        )



class RAIGes(RadarDataset):
    def __init__(self,
                 file_names,
                 labels,
                 transform=None,
                 preprocessing=None,
                 data_type=0,
                 filter_ges=None,
                 retain_fg=True,
                 need_contrastive_sample=False,
                 domain_ids=None,          # ★ 新增：每个样本的域标签
                 default_domain_id=None,   # ★ 新增：整份数据一个固定域标签（备用）
                 environment_ids=None,
                 return_environment_id=False):

        super().__init__(
            file_names,
            labels,
            transform,
            preprocessing,
            rai_data_path_map[data_type],
            data_type,
            need_contrastive_sample,
            domain_ids=domain_ids,
            default_domain_id=default_domain_id,
        )
        self.return_environment_id = bool(return_environment_id)
        if environment_ids is not None:
            environment_ids = np.asarray(environment_ids)
            assert len(environment_ids) == self.len, "environment_ids 长度必须和 file_names 一致"
        self.environment_ids = environment_ids

        # 手势过滤
        if filter_ges is not None:
            file_names = np.array(file_names)
            labels = np.array(labels)
            if retain_fg:
                labels[labels == filter_ges] = np.max(labels) + 1 - len(filter_ges)
            else:
                file_names = file_names[labels != filter_ges]
                labels = labels[labels != filter_ges]

        # 覆盖一下，确保 RadarDataset 里看到的是最新的 file_names / labels
        self.labels = labels
        self.file_names = file_names

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if not (self.need_contrastive_sample and self.return_environment_id):
            return sample
        if self.environment_ids is None:
            raise RuntimeError("return_environment_id=True 时必须提供 environment_ids")
        environment_id = int(self.environment_ids[index])
        # New interface:
        # (x, x_erasing, x_fill, domain_id, environment_id, label)
        return sample[:-1] + (environment_id, sample[-1])



if __name__ == '__main__':
    train_loc, test_loc = [1], [0, 2, 3, 4]
    train_users = [0, 1, 25, 14, 15, 16]
    train_env, test_env = [0], [1, 2, 3, 4, 5, 6, 7, 8]
    data_spliter = RAIGesDataSplitter()
    # env

    data_spliter.split_data(domain=1)
    env_samples = data_spliter.train_data_filenames
    env_name = ["clean",  "MPR", "Paper", "Chair", "Fabric", "FB", "LT", "LR", "Waving"]
    print_str = "env "
    for i in range(len(env_name)):
        print_str += f"{env_name[i]}:{len(env_samples[i])} {len(env_samples[i]) / 30966} "

    print(print_str)

    # loc
    data_spliter.split_data(domain=2)
    loc_samples = data_spliter.train_data_filenames
    loc_name = ["(0.8m, 0°)", "(1m, 0°)", "(1.2m, 0°)", "(1m, -30°)", "(1m, 30°)"]
    print_str = "location "
    for i in range(len(loc_name)):
        print_str += f"{loc_name[i]}:{len(loc_samples[i])}  {len(loc_samples[i]) / 30966} "
    print(print_str)
    # user
    data_spliter.split_data(domain=3)
    user_samples = data_spliter.train_data_filenames
    user_name = [i for i in range(30)]
    print_str = "users "
    part1 = 0
    part2 = 0
    count = 0
    ges_count = [0 for i in range(6)]
    for i in range(len(user_name)):
        env_set = []
        loc_set = []
        # '{ges}_{user}_{position}_{env}_s{sample}.npy'
        for samples in user_samples[i]:
            samples_split = samples.split('_')
            env_set.append(samples_split[3])
            loc_set.append(samples_split[2])
            ges_count[int(samples_split[0])] += 1
        env_set = set(env_set)
        loc_set = set(loc_set)
        print(f"u{i} env {env_set} loc {loc_set}")
        if i < 10 or 24 < i:
            part1 += len(user_samples[i])
            count += 1
        else:
            part2 += len(user_samples[i])
        print_str += f"u{user_name[i]}:{len(user_samples[i])} "
    print(print_str)
    print(f"user part1 {part1} {part1/30966} part2 {part2} {part2/30966} count {count}")
    print(f"gest count {ges_count}")

