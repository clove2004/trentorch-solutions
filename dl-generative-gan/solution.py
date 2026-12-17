import numpy as np

def bce_with_logits(logits, targets):
    # log(1 + exp(-|x|)) + max(x,0) - x*target
    loss = np.maximum(logits, 0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    return np.mean(loss)

def gan_loss(d_real_logits, d_fake_logits, is_discriminator=True):
    """Compute GAN loss.

    Args:
        d_real_logits: Discriminator logits for real samples, shape (N,).
        d_fake_logits: Discriminator logits for fake samples, shape (N,).
        is_discriminator: If True, compute discriminator loss; else generator loss.

    Returns:
        Scalar loss.
    """
    if is_discriminator:
        d_loss = bce_with_logits(d_real_logits, np.ones(len(d_real_logits)))
        g_loss = bce_with_logits(d_fake_logits, np.zeros(len(d_fake_logits)))
        return 0.5 * (d_loss + g_loss)
    else:
        g_loss = bce_with_logits(d_fake_logits, np.ones(len(d_fake_logits)))
        return g_loss
