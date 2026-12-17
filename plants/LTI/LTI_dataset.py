import torch
from plants import CostumDataset


class LTIDataset(CostumDataset):
    """
    Disturbance sequences for an LTI system, generated as in the robots dataset (plants/robots/robots_dataset.py):
        t = 0:   initial condition, std_ini * N(0, I) (added to x_init by the rollout of LTI_sys.py)
        t >= 1:  process noise w_t ~ std_process * N(0, I)
    Every sample has shape (horizon, state_dim).
    """
    def __init__(self, random_seed, horizon, state_dim, std_ini=0.2, std_process=0.0):
        # experiment and file names
        exp_name = 'LTI'
        file_name = 'data_T'+str(horizon)+'_n'+str(state_dim)+'_stdini'+str(std_ini)+'_RS'+str(random_seed)
        if std_process > 0:
            file_name += '_stdproc'+str(std_process)
        file_name += '.pkl'

        super().__init__(random_seed=random_seed, horizon=horizon, exp_name=exp_name, file_name=file_name)

        self.state_dim = state_dim
        self.std_ini = std_ini
        self.std_process = std_process  # std of the process noise w_t, t >= 1

    # ---- data generation ----
    def _generate_data(self, num_samples):
        data = torch.zeros(num_samples, self.horizon, self.state_dim)
        # initial condition around x_init at t = 0
        data[:, 0, :] = self.std_ini * torch.randn(num_samples, self.state_dim)
        # process noise at every time step t >= 1 (t = 0 carries the initial condition)
        data[:, 1:, :] = self.std_process * torch.randn(num_samples, self.horizon - 1, self.state_dim)

        assert data.shape[0]==num_samples
        return data
