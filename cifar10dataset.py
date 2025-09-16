import os
import tarfile
import hashlib
import pickle
import urllib.request
from typing import List, Dict, Any, Optional

import numpy as np
from mmengine.dataset import BaseDataset


class CIFAR10Dataset(BaseDataset):
    """基于 mmengine.BaseDataset 的 CIFAR-10 数据集实现（内存版）

    主要特性:
    - 自动下载与 MD5 校验
    - 读取原始 batch 文件并组合为 numpy 数组
    - 提供 metainfo['classes']
    - data_list 中每个样本包含:
        {
            'img': np.ndarray(H, W, 3, uint8),
            'gt_label': int,
            'idx': int
        }

    参数:
        data_root (str): 数据根目录，解压后会含 cifar-10-batches-py
        split (str): 'train' 或 'test'
        pipeline (list | callable): mmengine 风格的数据处理流水线
        download (bool): 若本地缺失则下载
        lazy_init (bool): 是否延迟初始化
    """
    base_folder = 'cifar-10-batches-py'
    url = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
    filename = 'cifar-10-python.tar.gz'
    tgz_md5 = 'c58f30108f718f92721af3b95e74349a'
    train_list = [
        ('data_batch_1', 'c99cafc152244af753f735de768cd75f'),
        ('data_batch_2', 'd4bba439e000b95fd0a9bffe97cbabec'),
        ('data_batch_3', '54ebc095f3ab1f0389bbae665268c751'),
        ('data_batch_4', '634d18415352ddfa80567beed471001a'),
        ('data_batch_5', '482c414d41f54cd18b22e5b47cb7c3cb'),
    ]
    test_list = [
        ('test_batch', '40351d587109b95175f43aff81a1287e'),
    ]
    meta_file = ('batches.meta', '5ff9c542aee3614f3951f8cda6e48888')
    meta_key = 'label_names'

    def __init__(self,
                 data_root: str,
                 split: str = 'train',
                 pipeline=None,
                 download: bool = False,
                 lazy_init: bool = False,
                 **kwargs):
        assert split in ('train', 'test')
        self.split = split
        self.download_flag = download
        super().__init__(
            ann_file=None,
            data_root=data_root,
            pipeline=pipeline,
            lazy_init=lazy_init,
            **kwargs
        )

    # ---------- 覆盖 BaseDataset 的关键方法 ----------
    def load_data_list(self) -> List[Dict[str, Any]]:
        root = self.data_root
        folder = os.path.join(root, self.base_folder)

        if not self._check_integrity(folder):
            if self.download_flag:
                self._download(root)
            else:
                raise RuntimeError('CIFAR-10 数据缺失或损坏，设置 download=True 可自动下载。')

        # 读取类别元数据
        self._load_meta(folder)

        file_list = self.train_list if self.split == 'train' else self.test_list
        data_chunks = []
        targets: List[int] = []
        for fname, checksum in file_list:
            path = os.path.join(folder, fname)
            with open(path, 'rb') as f:
                entry = pickle.load(f, encoding='latin1')
                data_chunks.append(entry['data'])  # shape: (10000, 3072)
                # CIFAR10 键名为 'labels'
                targets.extend(entry['labels'])

        # 合并并 reshape -> (N, 3, 32, 32) -> 转成 HWC
        data = np.vstack(data_chunks).reshape(-1, 3, 32, 32)
        data = data.transpose(0, 2, 3, 1)  # (N,32,32,3) uint8

        data_list: List[Dict[str, Any]] = []
        for idx, (img, label) in enumerate(zip(data, targets)):
            data_list.append({
                'idx': idx,
                'img': img,          # numpy.ndarray(H,W,3)
                'gt_label': label    # int
            })
        return data_list

    def get_data_info(self, idx: int) -> Dict[str, Any]:
        # 直接返回 data_list 中的条目（可在此扩展）
        return self.data_list[idx]

    # ---------- 元数据 ----------
    @property
    def metainfo(self) -> Dict[str, Any]:
        base = super().metainfo
        # 确保 'classes' 存在
        if 'classes' not in base and hasattr(self, '_classes'):
            base = {**base, 'classes': self._classes}
        return base

    # ---------- 内部工具 ----------
    def _download(self, root: str):
        os.makedirs(root, exist_ok=True)
        tar_path = os.path.join(root, self.filename)
        if not (os.path.exists(tar_path) and self._check_md5(tar_path, self.tgz_md5)):
            print(f'Downloading {self.url} -> {tar_path}')
            urllib.request.urlretrieve(self.url, tar_path)
        if not self._check_md5(tar_path, self.tgz_md5):
            raise RuntimeError('压缩包 MD5 校验失败。')
        # 解压
        with tarfile.open(tar_path, 'r:gz') as tar:
            def is_within_directory(directory, target):
                abs_directory = os.path.abspath(directory)
                abs_target = os.path.abspath(target)
                return os.path.commonpath([abs_directory]) == os.path.commonpath([abs_directory, abs_target])
            for member in tar.getmembers():
                target_path = os.path.join(root, member.name)
                if not is_within_directory(root, target_path):
                    raise Exception("Attempted Path Traversal in Tar File")
            tar.extractall(root)
        print('下载与解压完成。')

    def _check_integrity(self, folder: str) -> bool:
        if not os.path.isdir(folder):
            return False
        file_list = self.train_list + self.test_list
        for fname, md5 in file_list:
            path = os.path.join(folder, fname)
            if not (os.path.isfile(path) and self._check_md5(path, md5)):
                return False
        meta_path = os.path.join(folder, self.meta_file[0])
        if not (os.path.isfile(meta_path) and self._check_md5(meta_path, self.meta_file[1])):
            return False
        return True

    @staticmethod
    def _check_md5(path: str, md5: str) -> bool:
        if not os.path.isfile(path):
            return False
        hash_md5 = hashlib.md5()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                hash_md5.update(chunk)
        return hash_md5.hexdigest() == md5

    def _load_meta(self, folder: str):
        meta_path = os.path.join(folder, self.meta_file[0])
        with open(meta_path, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
            self._classes = data[self.meta_key]


# ---------------- 使用示例 ----------------
if __name__ == '__main__':
    # 简单测试：创建数据集并取一个样本
    ds = CIFAR10Dataset(
        data_root='/root/data',
        split='train',
        download=False,
        pipeline=None  # 可传入 mmengine 风格的 transforms 列表
    )
    print('数据量:', len(ds))
    sample = ds[0]
    print(sample.keys(), sample['img'].shape, sample['gt_label'])