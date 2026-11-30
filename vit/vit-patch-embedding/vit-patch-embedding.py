import numpy as np

def patch_embed(image: np.ndarray, patch_size: int,
                W_proj: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """
    Returns float64 patch embeddings with shape (B, N, D).
    """

    # extract the dimensions of the image
    batch, height, width, channel = image.shape

    # 3 stages
    # divided into a grid of non-overlapping square patches
    grid_height = height // patch_size
    grid_width = width // patch_size

    # crop out hte pixels that dont fit
    usable_image = image[:,:grid_height * patch_size, :grid_width * patch_size,:]

    # now we have image that can be equally divied into patches
    # lets reshape the image tensor to a squence of flattened patches with the formula

    patches = usable_image.reshape(batch, grid_height, patch_size, grid_width, patch_size, channel)

    # need to reshape to move the two patch size dimensions together
    patches = patches.permute(0,1,3,2,4,5)
    # flatten those dimensions
    # each patch is flattened into a vector of length P^2 C
    patches = patches.reshape(batch, grid_height * grid_width, patch_size**2 * channel)


    # flattedned vector is linearly projected

    z = torch.einsum('bnk,kd->bnd', patches, W_proj) + bias
    return z
    
        

    
    
    