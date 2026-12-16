"""Cache frozen image features for Dreamer behavior cloning."""

import torch
from torch.utils.data import DataLoader, Dataset


class PolicyImageEmbeddingDataset(Dataset):
    """Keep episode labels and CPU embeddings, without retaining raw images."""

    @torch.no_grad()
    def __init__(self, dataset, model_wrapper, device, frame_batch_size=256):
        if model_wrapper.model.training:
            raise ValueError('Image embedding caching requires the world model in eval mode')
        if frame_batch_size < 1:
            raise ValueError('frame_batch_size must be positive')
        self.samples = []
        for index in range(len(dataset)):
            images, *labels = dataset[index]
            chunks = []
            for frames in images.split(frame_batch_size):
                frames = frames.to(device, non_blocking=True)
                normalized = model_wrapper.preprocess_dataset_images(frames)
                chunks.append(model_wrapper.model.encode_images(normalized).cpu())
            self.samples.append((torch.cat(chunks), *labels))
        size = sum(sample[0].numel() * sample[0].element_size() for sample in self.samples)
        print(f'[info] Cached policy image embeddings for {len(self.samples)} episodes '
              f'({size / 1024**2:.1f} MiB on CPU)', flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def cache_policy_image_embeddings(loader, model_wrapper, device):
    """Preserve batching, shuffling, and RNG state while replacing image inputs."""
    dataset = PolicyImageEmbeddingDataset(loader.dataset, model_wrapper, device)
    return DataLoader(
        dataset,
        batch_sampler=loader.batch_sampler,
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
        pin_memory=loader.pin_memory,
        generator=loader.generator,
        worker_init_fn=loader.worker_init_fn,
    )
