import os.path
import random

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
import visdom
import torch.nn.functional as F

from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms

from log_helper import LogHelper
from torchmetrics.classification import MulticlassAUROC, MulticlassAveragePrecision
from sklearn.metrics import confusion_matrix

from result_collector import cross_domain_results
from datetime import datetime

# 0:RANGE_ANGLE_IMAGE
# 1:TIME_RANGE_ANGLE_IMAGE
# 2:COMPLEX_RANGE_DOPPLER
# 3:SINGLE_RANGE_DOPPLER
# 4:CROPPED_RANGE_DOPPLER_IMAGER
from utils import min_max_norm, get_rgb

RANGE_ANGLE_IMAGE = 'RANGE_ANGLE_IMAGE'
TIME_RANGE_ANGLE_IMAGE = 'TIME_RANGE_ANGLE_IMAGE'
COMPLEX_RANGE_DOPPLER = 'COMPLEX_RANGE_DOPPLER'
SINGLE_RANGE_DOPPLER = 'SINGLE_RANGE_DOPPLER'
CROPPED_RANGE_DOPPLER_IMAGER = 'CROPPED_RANGE_DOPPLER_IMAGER'
TIME_RANGE_DOPPLER_IMAGE = 'TIME_RANGE_DOPPLER_IMAGE'
CROPPED_RANGE_ANGLE_IMAGER = 'CROPPED_RANGE_ANGLE_IMAGER'
TIME_RANGE_DOPPLER_ANGLE_IMAGE = 'TIME_RANGE_DOPPLER_ANGLE_IMAGE'


def set_random_seed(seed=1998):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plot_confusion_matrix(best_ture_label, best_predict_label, title):
    cm = confusion_matrix(best_ture_label, best_predict_label)
    col_sum = np.sum(cm, axis=0)
    cm = np.round(100 * cm / col_sum[np.newaxis, :], 1)

    sns.heatmap(cm, annot=True, cmap='Blues', fmt='g')
    plt.xlabel('Predicted labels')
    plt.ylabel('True labels')
    plt.savefig('cm_{}.png'.format(title))
    plt.show()
    plt.clf()


def get_track(rai, data_len=None):
    a_mean = torch.mean(rai, dim=-1)
    r_mean = torch.mean(rai, dim=-2)

    # 灏嗙粨鏋滆繛鎺ヨ捣鏉?
    global_track = torch.cat((a_mean[None, :, :], r_mean[None, :, :]), dim=0)
    global_track = F.interpolate(global_track[None, :, :data_len, :], size=(32, 32))
    return torch.squeeze(global_track, dim=0)


def deep_rai_collate_fn(datas_and_labels):
    datas_and_labels = sorted(datas_and_labels, key=lambda x: x[0].size()[0], reverse=True)
    datas = [item[0] for item in datas_and_labels]
    labels = torch.stack([item[1] for item in datas_and_labels])
    # tracks = torch.stack([item[1] for item in datas_and_labels])
    data_lengths = [len(x) for x in datas]
    datas = pad_sequence(datas, batch_first=True, padding_value=0)
    return datas, torch.tensor(data_lengths), labels


def dynamic_sequence_collate_fn(datas_and_labels):
    datas_and_labels = sorted(datas_and_labels, key=lambda x: x[0].size()[0], reverse=True)
    datas = [item[0] for item in datas_and_labels]
    labels = torch.stack([item[-1] for item in datas_and_labels])
    data_lengths = [len(x) for x in datas]
    datas = pad_sequence(datas, batch_first=True, padding_value=0)
    return datas, torch.tensor(data_lengths), labels


def contrastive_diff_ges_collate_fn(datas_and_labels):
    """
    ContrastiveDiffGes 使用的 batch 组装函数。
    输入样本格式为 (x, x_erasing, x_fill, domain_id, label)，返回：
        x, x_erasing, x_fill, sequence_lengths, domain_ids, labels
    其中 domain_id 来自文件名中的环境编号，用于跨域对比损失。
    """
    datas_and_labels = sorted(datas_and_labels, key=lambda x: x[0].size()[0], reverse=True)

    datas = [item[0] for item in datas_and_labels]
    data_lengths = [len(x) for x in datas]
    datas = pad_sequence(datas, batch_first=True, padding_value=0)

    datas_erasing = pad_sequence([item[1] for item in datas_and_labels], batch_first=True, padding_value=0)
    datas_fill = pad_sequence([item[2] for item in datas_and_labels], batch_first=True, padding_value=0)
    domain_ids = torch.tensor([item[-2] for item in datas_and_labels], dtype=torch.long)
    labels = torch.stack([item[-1] for item in datas_and_labels])

    return datas, datas_erasing, datas_fill, torch.tensor(data_lengths), domain_ids, labels


data_transform = transforms.Compose([transforms.Normalize([0.008351375, 0.19578423, 0.55057484],
                                                          [0.050413016, 0.10166789, 0.09926387])])


def mt_unify_sequence(stm):
    normalized_stm = min_max_norm(stm.squeeze().numpy())
    rgb_stm = get_rgb(normalized_stm)
    rgb_stm = torch.from_numpy(rgb_stm).type(torch.float32)
    rgb_stm = data_transform(rgb_stm)
    return rgb_stm


def mt_collate_fn(datas_and_labels):
    dtm = [mt_unify_sequence(item[0]) for item in datas_and_labels]
    rtm = [mt_unify_sequence(item[1]) for item in datas_and_labels]
    dtm = torch.stack(dtm)
    rtm = torch.stack(rtm)
    dtm = F.interpolate(dtm, size=(64, 64), mode='bilinear', align_corners=False)
    rtm = F.interpolate(rtm, size=(64, 64), mode='bilinear', align_corners=False)

    labels = torch.stack([item[-1] for item in datas_and_labels])
    return dtm, rtm, labels


def time_spec_unify_sequence(x, size=(224, 224)):
    x = x.unsqueeze(0)
    x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
    return x[0]


def mt_collate_fn_dynamic(datas_and_labels):
    dtm = [time_spec_unify_sequence(mt_unify_sequence(item[0]), (64, 64)) for item in datas_and_labels]
    rtm = [time_spec_unify_sequence(mt_unify_sequence(item[1]), (64, 64)) for item in datas_and_labels]
    dtm = torch.stack(dtm)
    rtm = torch.stack(rtm)
    labels = torch.stack([item[-1] for item in datas_and_labels])
    return dtm, rtm, labels


def time_spec_collate_fn(datas_and_labels):
    datas1 = torch.stack([item[0][None, :] for item in datas_and_labels])
    datas2 = torch.stack([item[1][None, :] for item in datas_and_labels])
    datas3 = torch.stack([item[2][None, :] for item in datas_and_labels])
    datas1 = F.interpolate(datas1, size=(224, 224), mode='bilinear', align_corners=False)
    datas2 = F.interpolate(datas2, size=(224, 224), mode='bilinear', align_corners=False)
    datas3 = F.interpolate(datas3, size=(224, 224), mode='bilinear', align_corners=False)
    data = torch.cat((datas1, datas2, datas3), dim=1)
    labels = torch.stack([item[-1] for item in datas_and_labels])
    return data, labels


def mask_denoise_collate_fn(datas_and_labels):
    datas1 = torch.stack([item[1][None, :] for item in datas_and_labels])
    datas2 = torch.stack([item[0][None, :] for item in datas_and_labels])
    datas3 = torch.stack([item[2][None, :] for item in datas_and_labels])
    datas1 = F.interpolate(datas1, size=(224, 224), mode='bilinear', align_corners=False)
    datas2 = F.interpolate(datas2, size=(224, 224), mode='bilinear', align_corners=False)
    datas3 = F.interpolate(datas3, size=(224, 224), mode='bilinear', align_corners=False)
    labels = torch.stack([item[-1] for item in datas_and_labels])
    return datas1, datas2, datas3, labels


def time_spec_collate_fn_dynamic(datas_and_labels):
    datas1 = torch.stack([time_spec_unify_sequence(item[0][None, :]) for item in datas_and_labels])
    datas2 = torch.stack([time_spec_unify_sequence(item[1][None, :]) for item in datas_and_labels])
    datas3 = torch.stack([time_spec_unify_sequence(item[2][None, :]) for item in datas_and_labels])
    data = torch.cat((datas1, datas2, datas3), dim=1)
    labels = torch.stack([item[-1] for item in datas_and_labels])
    return data, labels


def rf_dual_collate_fn(datas_and_labels):
    datas1 = [item[0] for item in datas_and_labels]
    datas = pad_sequence(datas1, batch_first=True, padding_value=0)
    labels = torch.stack([item[-1] for item in datas_and_labels])
    data_lengths = [len(x) for x in datas]
    if len(datas.shape) > 4:
        shape = datas.shape
        datas = F.interpolate(datas.view(-1, shape[-3], shape[-2], shape[-1]), size=(32, 32), mode='bilinear',
                              align_corners=False)
        datas = datas.view(shape)
    else:
        datas = F.interpolate(datas, size=(32, 32), mode='bilinear', align_corners=False)
    return datas, torch.tensor(data_lengths), labels


def radar_net_unify_sequence(x):
    x = x.unsqueeze(0)
    x = F.interpolate(x, size=(x.size(-3), 24, 16), mode='trilinear', align_corners=False)
    x = torch.normal(mean=1, std=0.025, size=(1,)) * x
    return torch.squeeze(x)


def radar_net_collate_fn(datas_and_labels):
    datas_and_labels = sorted(datas_and_labels, key=lambda x: x[0].size()[0], reverse=True)
    datas = [radar_net_unify_sequence(item[0]) for item in datas_and_labels]
    labels = torch.stack([item[1] for item in datas_and_labels])
    data_lengths = [len(x) for x in datas]
    datas = pad_sequence(datas, batch_first=True, padding_value=0)
    return datas, torch.tensor(data_lengths), labels



default_data_type = {
    0: RANGE_ANGLE_IMAGE,
    1: RANGE_ANGLE_IMAGE,
    2: RANGE_ANGLE_IMAGE,
    3: COMPLEX_RANGE_DOPPLER,
    4: CROPPED_RANGE_DOPPLER_IMAGER,
    5: RANGE_ANGLE_IMAGE,
    6: RANGE_ANGLE_IMAGE,
    7: TIME_RANGE_DOPPLER_ANGLE_IMAGE,
    8: TIME_RANGE_DOPPLER_ANGLE_IMAGE,
    9: SINGLE_RANGE_DOPPLER,
    10: TIME_RANGE_DOPPLER_ANGLE_IMAGE
}


def get_model(model_type=0, dataset=None, domain=0,
              contrastive_use_domain_adv=False,
              lambda_dom=1.0,
              lambda_nce=0.02,
              domain_id_list=None):
    if model_type != 0:
        raise ValueError('Only model_type=0 (ContrastiveDiffGes) is supported.')

    # from model.DiffNet_dual_lstm_cat import ContrastiveDiffGes

    if domain_id_list is None:
        domain_id_list = (0, 1, 2, 3, 4, 5)
    domain_id_list = tuple(sorted(set(domain_id_list)))

    model = ContrastiveDiffGes(
        in_channels=1,
        num_classes=dataset.get_class_num(),
        lr=0.001,
        num_domains=len(domain_id_list),
        use_domain_adv=contrastive_use_domain_adv,
        lambda_dom=lambda_dom,
        lambda_nce=lambda_nce,
        domain_id_list=domain_id_list,
        fusion_mode='diffnet',
    )
    model_name = f'diffnet_{type(dataset).__name__}_{domain}'
    return model, model_name, contrastive_diff_ges_collate_fn


def get_auc_ap_computer(num_classes=6, device=None):
    auc_cp = MulticlassAUROC(num_classes=num_classes, average='macro').to(device)
    ap_cp = MulticlassAveragePrecision(num_classes=num_classes, average='macro').to(device)
    return auc_cp, ap_cp

def get_lr(epoch=200):
    lr_list = np.zeros(epoch)
    lr_list[:epoch // 2] = 0.001
    lr_list[epoch // 2:epoch // 2 + epoch // 4] = 0.0003
    lr_list[epoch // 2 + epoch // 4:] = 0.0001
    return lr_list


def get_dataloader(data_set, shuffle, batch_size, collate_fn, sw=None, num_workers=8, drop_last=False):
    loader = torch.utils.data.DataLoader(data_set, batch_size=batch_size, shuffle=shuffle,
                                         num_workers=num_workers,
                                         worker_init_fn=sw,
                                         pin_memory=True,
                                         collate_fn=collate_fn, drop_last=drop_last)
    return loader


def test_collate_fn(datas_and_labels):
    datas_and_labels = sorted(datas_and_labels, key=lambda x: x[0].size()[0], reverse=True)
    datas = [item[0] for item in datas_and_labels]
    labels = torch.stack([item[2] for item in datas_and_labels])
    data_lengths = [len(x) for x in datas]
    datas = pad_sequence(datas, batch_first=True, padding_value=0)
    fn = [item[-1] for item in datas_and_labels]
    return datas, torch.tensor(data_lengths), labels, fn


def cross_domain(augmentation=True, epoch=200, start_epoch=0, domain=1, data_type=None, model_type=0,
                 batch_size=128, train_index=None, test_index=None, need_test=False, val_time=1,
                 multistream=True, diff=True, attention=True, data_spliter=None, train_manager=None,
                 need_save_result=True, val_aug=False,
                 contrastive_use_domain_adv=False,
                 lambda_dom=0.4,
                 lambda_nce=0.02
                 ):
    if train_manager is None:
        train_manager = ModelTrainingManager(class_num=data_spliter.get_class_num())
    set_random_seed()
    if data_type is None:
        data_type = default_data_type[model_type]

    data_spliter.set_data_type(data_type=data_type)
    data_spliter.set_model_type(model_type)
    if need_test:
        start = 1
    else:
        start = 0

    num_domain = len(test_index) if test_index is not None else 0
    acc_auc_ap = np.zeros((val_time, num_domain + start, 3))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    for v_i in range(val_time):
        # domain, train_index, val_index, test_index, need_val, need_test, need_augmentation, is_reduction
        train_set, test_set, val_set = data_spliter.split_data(domain, train_index, None, None, need_val=True,
                                                               need_test=need_test, need_augmentation=augmentation)
        #model, model_name, collate_fn = get_model(model_type, data_spliter)
        # model_type=0 需要把训练环境列表传给模型，用于映射 domain_id。
        if model_type == 0 and train_index is not None:
            # domain_id_list 保持为真实环境编号，例如 [0, 1, 2, 3, 4, 5]。
            domain_id_list = sorted(set(train_index))
        else:
            domain_id_list = None

        model, model_name, collate_fn = get_model(
            model_type,
            dataset=data_spliter,
            domain=domain,
            contrastive_use_domain_adv=contrastive_use_domain_adv,
            lambda_dom=lambda_dom,
            lambda_nce=lambda_nce,
            domain_id_list=domain_id_list,
        )

        train_loader = get_dataloader(train_set, True, batch_size, collate_fn, train_manager.seed_worker, drop_last=True)
        if val_aug:
            val_set.transform = train_set.transform
        val_loader = get_dataloader(val_set, False, batch_size, collate_fn, train_manager.seed_worker)
        print('model:{} domain:{} len:{}'.format(model_name, domain, train_set.len))

        # ====== 璁?checkpoint 鍚嶅瓧鍖呭惈 train_index锛岄伩鍏嶄笉鍚岃缁冧簰鐩歌鐩?======
        # 渚嬪 train_index=[0,1,2] -> "..._trainenv0-1-2"
        if train_index is not None:
            try:
                _train_envs = sorted(set(int(x) for x in train_index))
            except TypeError:
                _train_envs = [int(train_index)]
            _train_tag = 'trainenv' + '-'.join(str(x) for x in _train_envs)
            # 淇濊瘉姣忔淇濆瓨鐨勬ā鍨嬪悕閮戒笉涓€鏍?
            model_name = f"{model_name}_{_train_tag}_{run_id}_v{v_i}"
        else:
            # 鍗充娇 train_index 涓虹┖锛屼篃寤鸿鍔犳椂闂存埑閬垮厤瑕嗙洊
            model_name = f"{model_name}_{run_id}_v{v_i}"

        train_manager.train_and_val(model, train_loader, val_loader, epoch, lr_list=[get_lr(epoch)],
                                    model_name=model_name)
        model = train_manager.load_model(model, model_name)
        acc_auc_ap[v_i], _ = test_model(
            model, test_set, test_index, collate_fn, train_manager, data_spliter,
            batch_size, need_test=need_test,
        )

        ##鐢诲煙6鐨勬贩娣嗙煩闃?
        # 鍙敾 test env=6 鐨勬贩娣嗙煩闃碉紙鏈€缁?best checkpoint锛?
        # target_env = 6
        # if test_index is not None and target_env in test_index:
        #     test_set_6 = data_spliter.get_dataset([target_env])
        #     test_loader_6 = get_dataloader(test_set_6, False, batch_size, collate_fn, train_manager.seed_worker)
        #
        #     acc6, _, auc6, ap6, pred6, true6 = train_manager.test_or_val(model, test_loader_6)
        #
        #     # title 寤鸿甯︿笂妯″瀷鍚?璁粌鍩燂紝閬垮厤琚鐩?
        #     plot_confusion_matrix(true6, pred6, title=f"{model_name}_testenv{target_env}")
        for target_env in [6, 7, 8]:
            if test_index is None or target_env not in test_index:
                continue

            test_set = data_spliter.get_dataset([target_env])
            test_loader = get_dataloader(
                test_set, False, batch_size, collate_fn, train_manager.seed_worker
            )

            acc, _, auc, ap, pred, true = train_manager.test_or_val(model, test_loader)

            plot_confusion_matrix(
                true, pred,
                title=f"{model_name}_678_testenv{target_env}"
            )

        ##鐢诲煙6鐨勬贩娣嗙煩闃电粨鏉?

    test_index = [] if test_index is None else test_index
    test_index = [-1] + test_index if need_test else test_index
    if need_save_result:
        cross_domain_results(model_name=model_name,
                             domain=domain,
                             train_indexes=train_index,
                             val_indexes=None,
                             test_indexes=test_index,
                             res=acc_auc_ap,
                             file_name='a_cross_domain_result_{dataset}.xlsx'.format(
                                 dataset=type(data_spliter).__name__))

    avg_acc_auc_ap = np.mean(acc_auc_ap, axis=0)
    for i, t_i in enumerate(test_index):
        train_manager.loger.log(
            'cross_domain:{} train:{} test:{} model:{} dataset:{} augmentation:{} need_diff:{} multistream:{} acc:{} auc:{} ap:{}'
            .format(domain, train_index, t_i, model_name, type(data_spliter).__name__,
                    augmentation, diff, multistream, avg_acc_auc_ap[i, 0], avg_acc_auc_ap[i, 1], avg_acc_auc_ap[i, 2]))
    return acc_auc_ap, model_name


def test_model(model, test_set, test_index, collate_fn, train_manager, data_spliter,
               batch_size=32, need_test=False):
    acc_auc_ap = []

    ##璁＄畻鏂瑰樊 娣诲姞
    class_acc_list = []
    num_classes = data_spliter.get_class_num() if hasattr(data_spliter, 'get_class_num') else train_manager.class_num

    def _fix_len(class_acc):
        class_acc = np.asarray(class_acc, dtype=float)
        if class_acc.shape[0] != num_classes:
            tmp = np.zeros((num_classes,), dtype=float)
            tmp[:min(num_classes, class_acc.shape[0])] = class_acc[:min(num_classes, class_acc.shape[0])]
            class_acc = tmp
        class_acc = np.nan_to_num(class_acc, nan=0.0, posinf=0.0, neginf=0.0)
        return class_acc

    if need_test:
        if test_set is not None and len(test_set) != 0:
            test_loader = get_dataloader(test_set, False, batch_size, collate_fn, train_manager.seed_worker)
            acc, _, auc, ap, pred_label, true_label = train_manager.test_or_val(model, test_loader)
            class_acc = _fix_len(get_acc_per_class(pred_label, true_label))
            acc_auc_ap.append([acc, auc, ap])
            class_acc_list.append(class_acc)
        else:
            # 娌℃暟鎹篃瑕佸崰浣嶏紝淇濊瘉 shape 瀵归綈
            acc_auc_ap.append([0.0, 0.0, 0.0])
            class_acc_list.append(np.zeros((num_classes,), dtype=float))

    if test_index is not None:
        for t_i in test_index:
            test_set_i = data_spliter.get_dataset([t_i])
            if test_set_i is not None and len(test_set_i) != 0:
                test_loader = get_dataloader(test_set_i, False, batch_size, collate_fn, train_manager.seed_worker)
                acc, _, auc, ap, pred_label, true_label = train_manager.test_or_val(model, test_loader)
                class_acc = _fix_len(get_acc_per_class(pred_label, true_label))
                acc_auc_ap.append([acc, auc, ap])
                class_acc_list.append(class_acc)
            else:
                acc_auc_ap.append([0.0, 0.0, 0.0])
                class_acc_list.append(np.zeros((num_classes,), dtype=float))

    class_acc_mat = np.stack(class_acc_list, axis=0) if len(class_acc_list) > 0 else np.zeros((0, num_classes))

    return np.array(acc_auc_ap), class_acc_mat


def k_fold(augmentation=True, epoch=200, data_type=None, model_type=0, batch_size=128,
           val_time=1, data_spliter=None,
           train_manager=None,
           domain=0,  # 鈽?鏂板锛氭寜鍝釜澶?domain 鍋氫氦鍙夐獙璇侊紙0/1/2/3锛?
           fold_indexes=None,  # 鈽?鏂板锛氬湪璇?domain 閲岀殑鍝簺瀛愬煙鍋?k-fold锛屼緥濡?[11,12,...,17]
           contrastive_use_domain_adv=False,
           lambda_dom=0.4,
           lambda_nce=0.02,
           ):
    if train_manager is None:
        train_manager = ModelTrainingManager(class_num=data_spliter.get_class_num())
    set_random_seed()
    if data_type is None:
        data_type = default_data_type[model_type]

    # in domain
    #domain = 0
    data_spliter.set_data_type(data_type=data_type)
    data_spliter.set_model_type(model_type)
    # ====== 閫夋嫨瑕佸弬涓庝氦鍙夐獙璇佺殑瀛愬煙 ======
    if fold_indexes is None:
        # 榛樿锛氱敤杩欎釜 domain 涓嬬殑鍏ㄩ儴瀛愬煙
        folds = [i for i in range(data_spliter.get_domain_num(domain))]
    else:
        # 鐢ㄦ埛鎸囧畾锛氫緥濡?domain=3, fold_indexes=[11,12,13,14,15,16,17]
        folds = list(fold_indexes)

    num_folds = len(folds)
    acc_auc_ap = np.zeros((val_time, num_folds, 3))
    #folds = [i for i in range(data_spliter.get_domain_num(0))]


    # 杩欓噷 val_time 涓€鑸氨鏄?1锛屾墍浠ュ彧鐢?acc_auc_ap[0, k, :]
    for k, fid in enumerate(folds):
        temp_val = [fid]
        temp_train = [i for i in folds if i not in temp_val]

        train_set, test_set, val_set = data_spliter.split_data(
            domain,
            train_index=temp_train,
            test_index=None,
            val_index=temp_val,
            need_val=True,
            need_test=False,
            need_augmentation=augmentation,
        )

        # ====== 鍏抽敭锛氭牴鎹?train_set.domain_ids 鑷姩鐢熸垚 env 鍩熷垪琛?======
        if model_type == 0 and hasattr(train_set, "domain_ids") and train_set.domain_ids is not None:
            # train_set.domain_ids 鐜板湪鏄瘡涓牱鏈殑 env_id
            domain_id_list = sorted(set(int(x) for x in train_set.domain_ids))
        else:
            domain_id_list = None
        # k_fold 中同样使用训练集携带的 domain_id 构建模型的域映射。
        model, model_name, collate_fn = get_model(
            model_type,
            dataset=data_spliter,
            domain=domain,
            contrastive_use_domain_adv=contrastive_use_domain_adv,
            lambda_dom=lambda_dom,
            lambda_nce=lambda_nce,
            domain_id_list=domain_id_list,
        )

        train_loader = get_dataloader(
            train_set, True, batch_size, collate_fn,
            train_manager.seed_worker, drop_last=True
        )
        val_loader = get_dataloader(
            val_set, False, batch_size, collate_fn,
            train_manager.seed_worker
        )

        print('model:{} domain:{} len:{} fid{}'.format(model_name, domain, train_set.len, fid))
        acc_auc_ap[0, k, 0], acc_auc_ap[0, k, 1], acc_auc_ap[0, k, 2], pred, label = \
            train_manager.train_and_val(
                model, train_loader, val_loader, epoch,
                lr_list=[get_lr(epoch)],
                model_name=model_name + f'_fold{temp_val}',
            )

    # k_fold 缁撴灉鏀堕泦锛歵est_indexes 鐢ㄥ疄闄呯殑 fold 绱㈠紩锛堟瘮濡傜敤鎴?11鈥?7 鎴?env 0鈥?锛?
    cross_domain_results(
        model_name=model_name,
        domain=domain,
        train_indexes=[-1],
        val_indexes=None,
        test_indexes=np.array(folds),
        res=acc_auc_ap,
        file_name='k_fold_fd7_{dataset}.xlsx'.format(
            dataset=type(data_spliter).__name__
        ),
    )

def train_split(augmentation=True, epoch=200, dataset_splitter=None, model_type=0, train_index=[0, 1, 2, 3, 4],
                test_index=[5, 6, 7], domain=1, need_test=False, data_type=None, multistream=True,
                diff=True, attention=True, res_test=False, batch_size=128):
    acc_auc_ap = []
    model_name = ''
    for i, v in enumerate(train_index):
        temp_train = [v]
        if res_test:
            temp_test = test_index + [t_v for t_i, t_v in enumerate(train_index) if t_v not in temp_train]
        else:
            temp_test = test_index
        res, model_name = cross_domain(augmentation=augmentation, model_type=model_type, data_type=data_type,
                                       domain=domain, batch_size=batch_size,
                                       train_index=temp_train, test_index=temp_test, val_time=1, need_test=need_test,
                                       multistream=multistream, diff=diff, attention=attention, epoch=epoch,
                                       need_save_result=False,
                                       data_spliter=dataset_splitter)
        acc_auc_ap.append(res)

    acc_auc_ap = np.concatenate(acc_auc_ap, axis=0)
    cross_domain_results(model_name=model_name,
                         domain=domain,
                         train_indexes=train_index,
                         val_indexes=None,
                         test_indexes=test_index,
                         res=acc_auc_ap,
                         file_name='a_cross_domain_result_{dataset}.xlsx'.format(
                             dataset=type(dataset_splitter).__name__))


def get_trans_lr(epoch=200):
    lr_list = np.zeros((4, epoch))
    lr_list[0, :epoch // 2] = 0.0003
    lr_list[1, :epoch // 2] = 0.0003
    lr_list[2, :epoch // 2] = 0.001
    lr_list[3, :epoch // 2] = 0.001
    lr_list[0, epoch // 2:] = 0.0003
    lr_list[1, epoch // 2:] = 0.0003
    lr_list[2, epoch // 2:] = 0.001
    lr_list[3, epoch // 2:] = 0.001
    return lr_list


def unpack_run_model(model, pack, device):
    labels = pack[-1].to(device)
    args = pack[:-1]
    for i, arg in enumerate(args):
        args[i] = args[i].to(device)
    outputs, labels, loss = model(labels, args)
    return outputs, labels, loss


def get_correct_num(outputs, labels):
    prediction = torch.argmax(outputs, 1)
    return (prediction == labels).sum().float().item()


def get_acc_per_class(pred_label, ture_label):
    conf_matrix = confusion_matrix(ture_label, pred_label)
    class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)
    return class_accuracy


class ModelTrainingManager:
    def __init__(self, device=None, criterion=None, optimizer=None, class_num=6, auc_compute=None,
                 ap_compute=None, need_print_result=True, print_step=100, visualize=False, vis_port=6006,
                 need_confusion_matrix=True, checkpoint_path='checkpoint_unseen_inter'):
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
        self.loger = LogHelper()
        self.need_print_result = need_print_result
        self.print_step = print_step
        self.ap_compute = ap_compute
        self.auc_compute = auc_compute
        self.class_num = class_num
        self.visualize_training_status = visualize
        self.checkpoint_path = checkpoint_path
        self.need_confusion_matrix = need_confusion_matrix
        self.trained_epoch = 0

        if criterion is None:
            self.criterion = nn.CrossEntropyLoss()
        if device is None:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.visualize_training_status:
            self.vis = visdom.Visdom(env='model result', port=vis_port)
        if auc_compute is None or ap_compute is None:
            self.auc_compute, self.ap_compute = get_auc_ap_computer(class_num)

    def set_class_num(self, n):
        self.class_num = n
        self.auc_compute, self.ap_compute = get_auc_ap_computer(n)

    def seed_worker(self, worker_id):
        seed = self.trained_epoch + worker_id + 1998  # + epoch
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

    def print_result(self, acc=0.0, auc=0.0, ap=0.0, loss=0.0, samples=0, correct_samples=0, is_training=False,
                     epoch=None, batch_index=None):
        if not self.need_print_result or (batch_index is not None and not is_training):
            return
        if batch_index is None:
            prefix = '[Train     ] ' if is_training else '[Validation] '
            msg = prefix + 'epoch:{epoch} loss:{loss:.5f} auc:{auc:.4f} ap:{ap:.4f} acc:{acc:.4f}'.format(
                epoch=epoch,
                loss=loss,
                auc=auc,
                ap=ap,
                acc=acc,
            ) + ' samples:{n} cor_samples:{cn}'.format(n=samples, cn=correct_samples)
            print(msg)
        elif batch_index % self.print_step == 0:
            msg = 'Training [{epoch}, {t}] loss:{loss:.4f} acc:{acc:.4f}'.format(
                epoch=epoch,
                t=batch_index,
                loss=loss,
                acc=acc,
            )
            print(msg)

    def visualize_curve(self, epoch, train_acc, train_loss, val_acc, val_loss, val_auc, val_ap):
        self.vis.line(X=np.array([epoch + 1]), Y=np.array([[train_acc, val_acc]]), win='acc',
                      update='append',
                      opts=dict(title='Train/val accuracy', xlabel='Epoch', ylabel='Accuracy',
                                legend=['Train accuracy', 'Val accuracy']))
        self.vis.line(X=np.array([epoch + 1]), Y=np.array([[train_loss, val_loss]]), win='loss',
                      update='append',
                      opts=dict(title='Train/val loss', xlabel='Epoch', ylabel='Loss',
                                legend=['Train loss', 'Val loss']))
        self.vis.line(X=np.array([epoch + 1]), Y=np.array([[val_auc, val_ap]]), win='ap',
                      update='append',
                      opts=dict(title='val auc/ap', xlabel='Epoch', ylabel='ap', legend=['Val auc', 'Val ap']))

    def checkpoint(self, epoch, model, model_name, val_loss):
        if not model_name.endswith('.pth'):
            model_name += '.pth'
        # torch.save({
        #     'epoch': epoch,
        #     'model_state_dict': model.state_dict(),
        #     # 'optimizer_state_dict': self.optimizer.state_dict(),
        #     'loss': val_loss
        # }, os.path.join(self.checkpoint_path, model_name))
        os.makedirs(self.checkpoint_path, exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            # 'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': val_loss
        }, os.path.join(self.checkpoint_path, model_name))
        print(
            '[Saved] model:{model_name} saved to fold:{path}'.format(model_name=model_name, path=self.checkpoint_path))

    def load_model(self, model, model_name):
        if not model_name.endswith('.pth'):
            model_name += '.pth'
        model.load_state_dict(torch.load(os.path.join(self.checkpoint_path, model_name))['model_state_dict'])
        return model

    def run_one_epoch(self, model, dataloader, epoch):
        running_loss = 0.0
        total_sample = 0.0
        correct_sample = 0.0
        ture_label = []
        predict_label = []
        for i, pack in enumerate(dataloader):
            outputs, labels, loss = unpack_run_model(model, pack, self.device)
            running_loss += loss.item()
            prediction = torch.argmax(outputs.detach(), 1)
            if not model.training:
                predict_label.extend([x.item() for x in prediction])
                ture_label.extend([x.item() for x in labels])
                self.auc_compute.update(outputs.detach(), labels)
                self.ap_compute.update(outputs.detach(), labels)
            total_sample += labels.size(0)
            correct_sample += (prediction == labels).sum().float().item()
            self.print_result(epoch=epoch, batch_index=i, loss=loss.item(), acc=correct_sample / total_sample,
                              is_training=model.training)
        train_acc = correct_sample / total_sample
        running_loss = running_loss / len(dataloader)
        if not model.training:
            auc = self.auc_compute.compute().item()
            ap = self.ap_compute.compute().item()
            self.auc_compute.reset()
            self.ap_compute.reset()
        else:
            auc = 0
            ap = 0
        self.print_result(epoch=epoch, acc=train_acc, auc=auc, ap=ap, loss=running_loss, is_training=model.training,
                          correct_samples=correct_sample, samples=total_sample)
        return train_acc, auc, ap, running_loss, predict_label, ture_label

    def train(self, model, dataloader, epoch):
        self.trained_epoch += 1
        model.train()
        acc, _, _, loss, _, _ = self.run_one_epoch(model, dataloader, epoch)
        return acc, loss

    def test_or_val(self, model, dataloader, epoch=-1):
        model.eval()
        acc, auc, ap, loss, pred_label, ture_label = self.run_one_epoch(model, dataloader, epoch)
        return acc, loss, auc, ap, pred_label, ture_label

    def train_and_val(self, model, train_dataloader, test_dataloader, total_epoch=200, start_epoch=0, lr_list=None,
                      model_name='test.pth', cm_title='test'):
        best_acc = 0
        best_loss = 1e9
        best_auc = 0
        best_ap = 0
        best_ture_label = []
        best_predict_label = []
        model = model.to(self.device)
        for epoch in range(start_epoch, total_epoch):
            if lr_list is not None:
                for i, lr in enumerate(lr_list):
                    model.optimizer.param_groups[i]['lr'] = lr[epoch]

            train_acc, train_loss = self.train(model, train_dataloader, epoch)
            val_acc, val_loss, val_auc, val_ap, pred_label, ture_label = self.test_or_val(model, test_dataloader, epoch)
            if self.visualize_training_status:
                self.visualize_curve(epoch, train_acc, train_loss, val_acc, val_loss, val_auc, val_ap)

            if val_acc > best_acc:
                best_acc = val_acc
                best_loss = val_loss
                best_ap = val_ap
                best_auc = val_auc
                best_ture_label = ture_label
                best_predict_label = pred_label
            # if epoch == (total_epoch - 1):
                self.checkpoint(epoch, model, model_name, val_loss)
            print('[Current Best] auc: %.5f, ap: %.5f, acc: %.5f' % (best_auc, best_ap, best_acc))
        print('[Training Finished] model:{model_name} auc:{auc:.5f}, ap:{ap:.5f}, acc:{acc:.5f}\n'.format(
            model_name=model_name,
            auc=best_auc,
            ap=best_ap,
            acc=best_acc))
        if self.need_confusion_matrix:
            plot_confusion_matrix(best_ture_label, best_predict_label, cm_title)

        return best_acc, best_auc, best_ap, best_predict_label, best_ture_label



