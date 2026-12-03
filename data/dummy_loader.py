"""
Hi team. this is the dummy data loader for u to use for now

this returns random tensors in its agreed format so yall can get started before i figure out 
how to get the real loader to work #efficient #concurrency #parallelism or smth like that

GOOD TO KNOW FOR YOU
    Conventions
    - cam_poses are the CAMERA_TO_WORLD (c2w) 4x4 matrices (PointOdyssey will store world to cam, real loader has it inverted)
    - camera axes: OpenCV style (basic +x is right, +y is down, +z goes forward)
    - query_uv is in PIXELS of the resized img (u,v) = (col, row)
    - timestamps are floats in [0, 1] across the clip
    - frame indices (src / tgt / ref) are going to be integers in [0, N)
    - xyz_target is in the REFERENCE camera's coordinates
    - visibility = 1 if visible in the target frame, 0 if occluded


    per sample shapes (DataLoader adds batch dim B in the front):
        images [N, 3, H, W] - float32
        cam_poses [N, 4, 4] - float32
        intrinsics [N, 3,3] - float32
        timestamps [N] - float32
        query_src_idx [Q] - int64
        query_uv [Q, 2] - float32
        query_tgt_idx [Q] - int64
        query_tgt_time [Q] - float32
        query_ref_idx [Q] - int64
        xyz_target [Q, 3] - float32
        visibility [Q] - float32



"""

import torch
from torch.utils.data import Dataset, DataLoader

def random_rotation(gen):
    #makes rand valid 3x3 rotation []
    q, r = torch.linalg.qr(torch.randn(3,3,generator = gen))
    q = q * torch.sign(torch.diagonal(r))
    if(torch.det(q)) < 0:
        q[:, 0] = -q[:, 0]
    return q

class DummyArrowDataset(Dataset):
    def __init__(self, num_samples = 100, num_frames = 4, height = 224, width = 224, num_queries = 256, seed = 0):
        self.num_samples = num_samples
        self.N = num_frames
        self.H = height
        self.W = width
        self.Q = num_queries
        self.seed = seed

    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        gen = torch.Generator().manual_seed(self.seed + idx)
        N, H, W, Q = self.N, self.H, self.W, self.Q

        images = torch.randn(N, 3, H, W, generator = gen)
        xyz_target = torch.randn(Q, 3, generator = gen)

        # all the camera stuff
        cam_poses = torch.eye(4).repeat(N, 1, 1)
        for i in range(N):
            cam_poses[i, :3, :3] = random_rotation(gen)
            cam_poses[i, :3, 3] = torch.randn(3, generator = gen)

        f = 0.8 * max(H, W)
        K = torch.tensor([[f, 0.0, W/2], [0.0, f, H/2], [0.0, 0.0, 1.0]])

        intrinsics = K.repeat(N, 1, 1)

        timestamps = torch.linspace(0.0, 1.0, N)

        #queries and visibility

        query_src_idx = torch.randint(0, N, (Q,), generator = gen)
        query_tgt_idx = torch.randint(0, N, (Q,), generator = gen)
        query_ref_idx = torch.randint(0, N, (Q,), generator = gen)
        query_uv = torch.rand(Q, 2, generator = gen) * torch.tensor([W, H])
        query_tgt_time = timestamps[query_tgt_idx]

        xyz_target[:, 2] = xyz_target[:, 2].abs() + 1.0
        visibility = (torch.rand(Q, generator = gen) >0.2).float()


        return{
            "images": images,
            "xyz_target": xyz_target,
            "cam_poses": cam_poses,
            "intrinsics": intrinsics,
            "timestamps": timestamps,
            "query_src_idx": query_src_idx,
            "query_uv": query_uv,
            "query_tgt_idx": query_tgt_idx,
            "query_tgt_time": query_tgt_time, 
            "query_ref_idx": query_ref_idx,
            "visibility": visibility,

        }

def get_dummy_loader(batch_size = 2, **kwargs):
    return DataLoader(DummyArrowDataset(**kwargs), batch_size = batch_size, shuffle = True);

if __name__ == "__main__":
    sample = next(iter(get_dummy_loader()))
    for k, v in sample.items():
        print(k, tuple(v.shape), v.dtype)