import torch


def characteristic_polynomial(eigenvalues: torch.Tensor) -> torch.Tensor:
    """
    Coefficients of p(s) = prod_i (s - lambda_i) = s^n + a_{n-1} s^{n-1} + ... + a_1 s + a_0.

    Return:
        - tensor [1, a_{n-1}, ..., a_1, a_0] of length n + 1 (highest power first).
    """
    coeffs = torch.ones(1, dtype=eigenvalues.dtype)
    for lam in eigenvalues:
        # multiply the current polynomial by (s - lam)
        coeffs = torch.cat((coeffs, torch.zeros(1, dtype=coeffs.dtype))) - lam * torch.cat((torch.zeros(1, dtype=coeffs.dtype), coeffs))
    return coeffs


def controllable_canonical_form(coeffs: torch.Tensor):
    """
    A_prov, B_prov in controllable canonical form for the monic polynomial [1, a_{n-1}, ..., a_0]:
    ones on the superdiagonal, last row [-a_0, -a_1, ..., -a_{n-1}], B_prov = [0, ..., 0, 1]^T.
    """
    n = coeffs.numel() - 1
    A_prov = torch.diag(torch.ones(n - 1, dtype=coeffs.dtype), diagonal=1)
    A_prov[-1, :] = -torch.flip(coeffs[1:], dims=[0])                 # [-a_0, -a_1, ..., -a_{n-1}]
    B_prov = torch.zeros(n, 1, dtype=coeffs.dtype)
    B_prov[-1, 0] = 1.0
    return A_prov, B_prov


def random_stable_system(state_dim: int, M: torch.Tensor, eig_low: float = -1.0, eig_high: float = -0.5,
                         random_seed: int = None, dtype: torch.dtype = torch.float64):
    """
    Random LTI system (A, B) with real eigenvalues of A sampled uniformly in [eig_low, eig_high):
        1) sample the eigenvalues lambda_i of A;
        2) build the characteristic polynomial s^n + a_{n-1} s^{n-1} + ... + a_0;
        3) build A_prov, B_prov in controllable canonical form;
        4) change of basis with the invertible matrix M: A = M^{-1} A_prov M, B = M^{-1} B_prov.
    The change of basis preserves the eigenvalues (and controllability), so A has exactly the sampled eigenvalues.
    NB: for the discrete-time plant of LTI_sys.py, stability requires |lambda_i| < 1.
    NB: the controllable canonical form is badly conditioned when eigenvalues are close to each other: rounding A to
    float32 can move them visibly (even making them complex), so A and B are returned in float64 by default.

    Args:
        - state_dim: dimension n of the state.
        - M: invertible matrix of shape (n, n).
        - eig_low, eig_high: interval of the eigenvalues.
        - random_seed: seed of a local generator (None: global torch RNG).
        - dtype: dtype of the returned tensors (default float64).
    Return:
        - A (n, n), B (n, 1), eigenvalues (n,).
    """
    out_dtype, dtype = dtype, torch.float64                              # always build in double precision
    M = torch.as_tensor(M, dtype=dtype)
    assert M.shape == (state_dim, state_dim), "M must have shape (state_dim, state_dim) = (%i, %i)" % (state_dim, state_dim)
    assert torch.linalg.matrix_rank(M) == state_dim, "M must be invertible"
    assert eig_low < eig_high, "eig_low must be smaller than eig_high"

    generator = torch.Generator().manual_seed(random_seed) if random_seed is not None else None
    eigenvalues = eig_low + (eig_high - eig_low) * torch.rand(state_dim, generator=generator, dtype=dtype)
    coeffs = characteristic_polynomial(eigenvalues)
    A_prov, B_prov = controllable_canonical_form(coeffs)
    M_inv = torch.linalg.inv(M)
    A = M_inv @ A_prov @ M
    B = M_inv @ B_prov
    return A.to(out_dtype), B.to(out_dtype), eigenvalues.to(out_dtype)
