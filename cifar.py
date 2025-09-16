import os
import pickle
from mmengine.dataset import BaseDataset
import numpy as np

class Cifar10(BaseDataset):


    train_list = [
        ['data_batch_1', 'c99cafc152244af753f735de768cd75f'],
        ['data_batch_2', 'd4bba439e000b95fd0a9bffe97cbabec'],
        ['data_batch_3', '54ebc095f3ab1f0389bbae665268c751'],
        ['data_batch_4', '634d18415352ddfa80567beed471001a'],
        ['data_batch_5', '482c414d41f54cd18b22e5b47cb7c3cb'],
    ]

    test_list = [
        ['test_batch', '40351d587109b95175f43aff81a1287e'],
    ]
    
    def __init__(self,
                 data_root : str, 
                 train : bool = True
                 ):
        self.data_root = data_root
        self.train = train
        self._load_meta()
        
        super().__init__(data_root=data_root)

    def _load_meta(self):
        meta_file = 'batches.meta'
        meta_file_full_path = os.path.join(self.data_root, meta_file)
        if not os.path.isfile(meta_file_full_path):
            raise FileNotFoundError(f'未找到元数据文件: {meta_file_full_path}')
        with open(meta_file_full_path, 'rb') as infile:
            data = pickle.load(infile, encoding='latin1')
            self.classes = data["label_names"]
            # print(f'类别标签: {self.classes}')
            # 类别标签: ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

    def load_data_list(self) -> list[dict]:
        file_paths = self.train_list if self.train else self.test_list
        
        origin_data = []
        targets = []

        for file_name, md5 in file_paths:
            file_path = os.path.join(self.data_root, file_name)
            with open(file_path, 'rb') as f:
                entry = pickle.load(f, encoding='latin1') 
                origin_data.append(entry['data'])
                label_name = 'labels' if 'labels' in entry else 'fine_labels'
                if label_name in entry:
                    targets.extend(entry[label_name])

        data_flat = np.vstack(origin_data).reshape(-1, 3, 32, 32)
        data_flat = data_flat.transpose(0, 2, 3, 1)  # (N,32,32,3) uint8
        
        # 不需要使用self.data_list, 该函数返回会直接赋值给self.data_list
        data_list = []
        for idx, (img, label) in enumerate(zip(data_flat, targets)):
            data_info = dict(idx=idx, img=img, gt_label=label)
            data_list.append(data_info)

        print(f"data size: {data_list.__len__()}")
        return data_list

if __name__ == '__main__':
    train_data = Cifar10(data_root='/root/data/cifar10/cifar-10-batches-py', 
                         train=True)
    # 结束之后data_list会被释放, 这里将其尽心了pickle序列化，方便多进程读取
    print(f"train data size: {train_data.data_list.__len__()}")