import os
import random
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torchvision.datasets.folder import default_loader, IMG_EXTENSIONS
from torch.utils.data import Dataset
from diffusers.utils.torch_utils import randn_tensor
from torchvision import transforms as T
from diffusion.data.builder import get_data_path, DATASETS
from diffusion.utils.logger import get_root_logger

import json


@DATASETS.register_module()
class InternalData(Dataset):
    def __init__(self,
                 root,
                 image_list_json='data_info.json',
                 transform=None,
                 resolution=256,
                 sample_subset=None,
                 load_vae_feat=False,
                 input_size=32,
                 patch_size=2,
                 mask_ratio=0.0,
                 load_mask_index=False,
                 max_length=120,
                 config=None,
                 image_root=None,
                 load_semantic_masks=False,
                 load_semantic_edges=False,
                 semantic_edge_index=None,
                 max_semantic_edges=24,
                 **kwargs):
        self.root = get_data_path(root)
        self.image_root = get_data_path(image_root) if image_root else None
        self.transform = transform
        self.load_vae_feat = load_vae_feat
        self.ori_imgs_nums = 0
        self.resolution = resolution
        self.N = int(resolution // (input_size // patch_size))
        self.mask_ratio = mask_ratio
        self.load_mask_index = load_mask_index
        self.max_lenth = max_length
        self.load_semantic_masks = load_semantic_masks
        # --- parsed object->attribute edges (B1/B2, see tools/build_edge_index.py)
        # Stored as a padded (max_semantic_edges, 2) list of token index pairs
        # plus a count, so the default collate can stack it across samples.
        # Loaded lazily so that DataLoader workers only pay for it when enabled.
        self.load_semantic_edges = load_semantic_edges
        self.semantic_edge_index = semantic_edge_index
        self.max_semantic_edges = max_semantic_edges
        self._edge_lookup = None
        self.meta_data_clean = []
        self.img_samples = []
        self.txt_feat_samples = []
        self.vae_feat_samples = []
        self.mask_index_samples = []
        self.prompt_samples = []

        image_list_json = image_list_json if isinstance(image_list_json, list) else [image_list_json]
        for json_file in image_list_json:
            meta_data = self.load_json(os.path.join(self.root, 'partition', json_file))
            self.ori_imgs_nums += len(meta_data)
            meta_data_clean = [item for item in meta_data if item['ratio'] <= 4]
            self.meta_data_clean.extend(meta_data_clean)
            image_root = self.image_root or self.root.replace('InternData', 'InternImgs')
            self.img_samples.extend([os.path.join(image_root, item['path']) for item in meta_data_clean])
            feature_name = lambda item, ext: '_'.join(item['path'].rsplit('/', 1)).rsplit('.', 1)[0] + ext
            self.txt_feat_samples.extend([os.path.join(self.root, 'caption_feature_wmask', feature_name(item, '.npz')) for item in meta_data_clean])
            self.vae_feat_samples.extend([os.path.join(self.root, f'img_vae_features_{resolution}resolution/noflip', feature_name(item, '.npy')) for item in meta_data_clean])
            self.prompt_samples.extend([item['prompt'] for item in meta_data_clean])

        # Set loader and extensions
        if load_vae_feat:
            self.transform = None
            self.loader = self.vae_feat_loader
        else:
            self.loader = default_loader

        if sample_subset is not None:
            self.sample_subset(sample_subset)  # sample dataset for local debug
        logger = get_root_logger() if config is None else get_root_logger(os.path.join(config.work_dir, 'train_log.log'))
        logger.info(f"T5 max token length: {self.max_lenth}")

    def getdata(self, index):
        img_path = self.img_samples[index]
        npz_path = self.txt_feat_samples[index]
        npy_path = self.vae_feat_samples[index]
        prompt = self.prompt_samples[index]
        data_info = {
            'img_hw': torch.tensor([torch.tensor(self.resolution), torch.tensor(self.resolution)], dtype=torch.float32),
            'aspect_ratio': torch.tensor(1.)
        }

        img = self.loader(npy_path) if self.load_vae_feat else self.loader(img_path)
        txt_info = np.load(npz_path)
        txt_fea = torch.from_numpy(txt_info['caption_feature'])     # 1xTx4096
        attention_mask = torch.ones(1, 1, txt_fea.shape[1])     # 1x1xT
        if 'attention_mask' in txt_info.keys():
            attention_mask = torch.from_numpy(txt_info['attention_mask'])[None]
        if txt_fea.shape[1] > self.max_lenth:
            txt_fea = txt_fea[:, :self.max_lenth]
            attention_mask = attention_mask[..., :self.max_lenth]
        elif txt_fea.shape[1] < self.max_lenth:
            pad = self.max_lenth - txt_fea.shape[1]
            txt_fea = torch.cat([txt_fea, txt_fea[:, -1:].repeat(1, pad, 1)], dim=1)
            attention_mask = torch.cat([attention_mask, torch.zeros(1, 1, pad)], dim=-1)
        if self.load_semantic_masks:
            if 'semantic_token_masks' not in txt_info:
                raise KeyError(
                    f'Missing semantic_token_masks in {npz_path}. '
                    'Run tools/prepare_semantic_masks.py before semantic training.'
                )
            semantic_masks = torch.from_numpy(txt_info['semantic_token_masks']).float()
            if semantic_masks.shape[0] != 3:
                raise ValueError(f'semantic_token_masks in {npz_path} must have shape [3, T]')
            if semantic_masks.shape[1] > self.max_lenth:
                semantic_masks = semantic_masks[:, :self.max_lenth]
            elif semantic_masks.shape[1] < self.max_lenth:
                semantic_masks = torch.cat([
                    semantic_masks,
                    torch.zeros(3, self.max_lenth - semantic_masks.shape[1]),
                ], dim=1)
            data_info['semantic_token_masks'] = semantic_masks

        if self.load_semantic_edges:
            pairs = self.edge_pairs_for(stem=Path(npz_path).stem)
            padded = torch.full((self.max_semantic_edges, 2), -1, dtype=torch.long)
            count = min(len(pairs), self.max_semantic_edges)
            for row, (obj_token, attr_token) in enumerate(pairs[:count]):
                padded[row, 0] = obj_token
                padded[row, 1] = attr_token
            data_info['semantic_edges'] = padded
            data_info['semantic_edge_count'] = torch.tensor(count, dtype=torch.long)

        if self.transform:
            img = self.transform(img)

        data_info['prompt'] = prompt
        return img, txt_fea, attention_mask, data_info

    def edge_pairs_for(self, stem):
        """Parsed (object_token, attribute_token) pairs for one sample.

        The index is loaded once per DataLoader worker and cached; it is a few
        MB, so this is far cheaper than regenerating the 79 GB feature archives.
        """
        if self._edge_lookup is None:
            if not self.semantic_edge_index:
                raise ValueError(
                    'load_semantic_edges=True requires semantic_edge_index to be set '
                    '(build it with tools/build_edge_index.py)')
            with np.load(self.semantic_edge_index, allow_pickle=False) as archive:
                edge_array = archive['edges']
                stems = [str(s) for s in archive['stems']]
            by_sample = {}
            for sample_index, obj_token, attr_token in edge_array:
                by_sample.setdefault(int(sample_index), []).append(
                    (int(obj_token), int(attr_token)))
            self._edge_lookup = {'stems': {s: i for i, s in enumerate(stems)},
                                 'pairs': by_sample}
        sample_index = self._edge_lookup['stems'].get(str(stem))
        if sample_index is None:
            return []
        return self._edge_lookup['pairs'].get(sample_index, [])

    def __getitem__(self, idx):
        for _ in range(20):
            try:
                return self.getdata(idx)
            except Exception as e:
                print(f"Error details: {str(e)}")
                idx = np.random.randint(len(self))
        raise RuntimeError('Too many bad data.')

    def get_data_info(self, idx):
        data_info = self.meta_data_clean[idx]
        return {'height': data_info['height'], 'width': data_info['width']}

    @staticmethod
    def vae_feat_loader(path):
        # [mean, std]
        mean, std = torch.from_numpy(np.load(path)).chunk(2)
        sample = randn_tensor(mean.shape, generator=None, device=mean.device, dtype=mean.dtype)
        return mean + std * sample

    def load_ori_img(self, img_path):
        # 加载图像并转换为Tensor
        transform = T.Compose([
            T.Resize(256),  # Image.BICUBIC
            T.CenterCrop(256),
            T.ToTensor(),
        ])
        return transform(Image.open(img_path))

    def load_json(self, file_path):
        with open(file_path, 'r') as f:
            meta_data = json.load(f)

        return meta_data

    def sample_subset(self, ratio):
        sampled_idx = random.sample(list(range(len(self))), int(len(self) * ratio))
        self.img_samples = [self.img_samples[i] for i in sampled_idx]

    def __len__(self):
        return len(self.img_samples)

    def __getattr__(self, name):
        if name == "set_epoch":
            return lambda epoch: None
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

