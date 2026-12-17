import torch, time, copy
import torch.nn as nn
import numpy as np

from config import device
from .contractive_ren import ContractiveREN
from controllers.ssm import DeepSSM
from l2ru_ssm import L2RUOperator
from controllers.ssm_massai import SSMMassai


class PerfBoostController(nn.Module):
    """
    Performance boosting controller, following the paper:
        "Learning to Boost the Performance of Stable Nonlinear Systems".
    Implements a state-feedback controller with stability guarantees.
    NOTE: When used in closed-loop, the controller input is the measured state of the plant
          and the controller output is the input to the plant.
    This controller has a memory for the last input ("self.last_input") and the last output ("self.last_output").
    """

    #MANTENERE SOLO SSM_MASSAI

    def __init__(self,
                 noiseless_forward,
                 input_init: torch.Tensor,
                 output_init: torch.Tensor,
                 nn_type: str = "REN",
                 dim_internal: int = 8,
                 output_amplification: float = 20,
                 output_saturation: torch.Tensor = None,
                 zero_input_after_w0: bool = False,
                 # SSM properties
                 scaffolding_nonlin: str = None,
                 dim_middle: int = 6,
                 dim_scaffolding: int = 30,
                 rmin: float = 0.9,
                 rmax: float = 1.0,
                 max_phase: float = 6.283,
                 # acyclic REN properties
                 dim_nl: int = 8,
                 initialization_std: float = 0.5,
                 pos_def_tol: float = 0.001,
                 contraction_rate_lb: float = 1.0,
                 ren_internal_state_init=None,
                 # L2RU properties (see l2ru_ssm.py). n = dim_internal; None -> value in l2ru_ssm.py
                 l2ru_gamma_hat: float = None,
                 l2ru_n_stages: int = None,
                 # DeepSSM of Massai et al. (controllers/ssm_massai.py), used when nn_type='SSM_MASSAI'
                 massai_param: str = "l2ru",
                 massai_d_model: int = 8,
                 massai_d_state: int = 8,
                 massai_n_layers: int = 2,
                 massai_gamma: float = 2.0,
                 massai_train_gamma: bool = True,
                 massai_ff: str = "LGLU2",
                 massai_scale: float = 1.0,
                 massai_d_hidden: int = 4,
                 massai_nl_layers: int = 3,
                 massai_init: str = "eye",
                 massai_mode: str = "loop",
                 massai_kwargs: dict = None,
                 ):
        """
         Args:
            noiseless_forward:            System dynamics without process noise. It can be TV.
            input_init (torch.Tensor):    Initial input to the controller.
            output_init (torch.Tensor):   Initial output from the controller before anything is calculated.
            nn_type (str):                Which NN model to use for the Emme operator (Options: 'REN', 'SSM', 'L2RU' or 'SSM_MASSAI')
            dim_internal (int):           Internal state (x) dimension.
            output_amplification (float): Scaling factor applied to the controller output. Default is 20.
            output_saturation (torch.Tensor): [Optional] bound u_max (scalar or one value per output) of the smooth
                                          saturation u = u_max * tanh(v / u_max) applied after the amplification.
                                          It is 1-Lipschitz with sat(0) = 0 and |sat(v)| <= |v|, so the L2 bound of
                                          the operator ŵ -> u is not increased. Default None (no saturation).
            zero_input_after_w0 (bool):   [Optional] switch: if True, the operator M receives the reconstructed ŵ_0
                                          at the first step and only zeros afterwards, i.e. u is the free response
                                          of M to the initial condition (open loop). Default False.
            ##### SSM-specific args:
            scaffolding_nonlin (str):     Non-linearity used in SSMs for scaffolding.
            dim_middle (int):             [Optional] Middle dimension for SSM deep architecture. Default is 6.
            dim_scaffolding (int):        [Optional] Dimension of the hidden layers of scaffolding for SSM architecture. Only used for MLP and coupling_layers scaffolding. Default is 30.
            rmin (float):                 [Optional] Minimum radius for SSM LRU initialization. Default is 0.9.
            rmax (float):                 [Optional] Maximum radius for SSM LRU initialization. Default is 1.0.
            max_phase (float):            [Optional] Maximum phase for SSM LRU initialization. Default is 6.283.
            ##### REN-specific args:
            dim_nl (int):                 Dimension of the input ("v") and output ("w") of the NL static block of REN.
            initialization_std (float):   [Optional] Weight initialization. Set to 0.1 by default.
            pos_def_tol (float):          [Optional] Positive and negligible scalar to force positive definite matrices.
            contraction_rate_lb (float):  [Optional] Lower bound on the contraction rate. Default to 1.
            ren_internal_state_init (torch.Tensor): [Optional] Initial state of the REN. Default to 0 when None.
            ##### L2RU-specific args (nn_type='L2RU'; the square core size n is dim_internal):
            l2ru_gamma_hat (float):       [Optional] Prescribed L2-bound gamma_hat of M. Default GAMMA_HAT in l2ru_ssm.py.
            l2ru_n_stages (int):          [Optional] Number r of SSL stages. Default R_STAGES in l2ru_ssm.py.
            ##### SSM_MASSAI-specific args (see controllers/ssm_massai.py):
            massai_param (str):           LTI core: 'l2ru', 'zak', 'l2n', 'l2nt', 'tv', 'tvc' (certified) or 'lru'. Default 'l2ru'.
            massai_d_model (int):         Width of the SSLs (for 'l2ru' also the square core size n). Default 8.
            massai_d_state (int):         State size of the core (ignored by 'l2ru'). Default 8.
            massai_n_layers (int):        Number r of SSL stages. Default 2.
            massai_gamma (float):         Prescribed L2-bound gamma_hat of M. None -> no certificate. Default 2.0.
            massai_train_gamma (bool):    Trainable per-core bounds gamma_i. Default True.
            massai_ff (str):              Nonlinearity: 'LGLU2', 'BLGLU2', 'MBLIP', 'TLIP' (certified), 'GLU', 'MLP'. Default 'LGLU2'.
            massai_scale (float):         Initial Lipschitz bound zeta_i of the nonlinearity. Default 1.0.
            massai_d_hidden (int):        Hidden width of the nonlinearity. Default 4.
            massai_nl_layers (int):       Hidden layers of the nonlinearity. Default 3.
            massai_init (str):            Core initialization ('eye' or 'rand'). Default 'eye'.
            massai_mode (str):            Simulation mode ('loop' or 'scan'). Default 'loop'.
            massai_kwargs (dict):         [Optional] Any other argument of neural_ssm.DeepSSM (e.g. rmin, rmax, max_phase).
        """
        super().__init__()

        self.output_amplification = output_amplification
        self.zero_input_after_w0 = zero_input_after_w0
        self.register_buffer('output_saturation', None if output_saturation is None
                             else torch.as_tensor(output_saturation).reshape(1, 1, -1))

        # set initial conditions
        self.input_init = input_init.reshape(1, -1)
        self.output_init = output_init.reshape(1, -1)

        # set dimensions
        self.dim_in = self.input_init.shape[-1]
        self.dim_out = self.output_init.shape[-1]

        # set type of nn for emme
        self.nn_type = nn_type
        # define Emme as REN or SSM
        if nn_type == "REN":
            self.emme = ContractiveREN(
                dim_in=self.dim_in, dim_out=self.dim_out, dim_internal=dim_internal,
                dim_nl=dim_nl, initialization_std=initialization_std,
                internal_state_init=ren_internal_state_init,
                pos_def_tol=pos_def_tol, contraction_rate_lb=contraction_rate_lb
            ).to(device)
        elif nn_type == "SSM":
            # define the SSM
            self.emme = DeepSSM(
                dim_in=self.dim_in,
                dim_out=self.dim_out,
                dim_internal=dim_internal,
                dim_middle=dim_middle,
                dim_scaffolding=dim_scaffolding,
                scan=False,
                rmin=rmin,
                rmax=rmax,
                max_phase=max_phase,
                internal_state_init=None,
                scaffolding_nonlin=scaffolding_nonlin
            ).to(device)
        elif nn_type == "L2RU":
            # L2RU with certified L2-bound gamma_hat (built from the SSM library)
            self.emme = L2RUOperator(
                n_u=self.dim_in, n_y=self.dim_out, n_state=dim_internal,
                r_stages=l2ru_n_stages, gamma_hat=l2ru_gamma_hat,
            ).to(device)
        elif nn_type == "SSM_MASSAI":
            # DeepSSM of Massai et al. (SSM library), with any core and certified L2-bound massai_gamma
            self.emme = SSMMassai(
                dim_in=self.dim_in, dim_out=self.dim_out,
                param=massai_param, d_model=massai_d_model, d_state=massai_d_state,
                n_layers=massai_n_layers, gamma=massai_gamma, train_gamma=massai_train_gamma,
                ff=massai_ff, scale=massai_scale, d_hidden=massai_d_hidden,
                nl_layers=massai_nl_layers, init=massai_init, mode=massai_mode,
                **(massai_kwargs or {}),
            ).to(device)
        else:
            raise ValueError("Model for emme not implemented")
        
        # set the number of parameters
        self.num_params = sum(p.numel() for p in self.emme.parameters() if p.requires_grad)

        # define the system dynamics without process noise
        self.noiseless_forward = noiseless_forward

        # Initialize internal variables
        self.reset()

    def reset(self):
        """
        set time to 0 and reset to initial state.
        """
        self.t = 0  # time
        self.last_input = self.input_init.detach().clone()
        self.last_output = self.output_init.detach().clone()
        self.emme.reset()  # reset emme states to the initial value

    def forward(self, input_t: torch.Tensor):
        """
        Forward pass of the controller.

        Args:
            input_t (torch.Tensor): Input with the size of (batch_size, 1, self.dim_in).
            # NOTE: when used in closed-loop, "input_t" is the measured states.

        Return:
            y_out (torch.Tensor): Output with (batch_size, 1, self.dim_out).
        """

        # apply noiseless forward to get noise less input (noise less state of the plant)
        u_noiseless = self.noiseless_forward(
            t=self.t,
            x=self.last_input,  # last input to the controller is the last state of the plant
            u=self.last_output  # last output of the controller is the last input to the plant
        )  # shape = (self.batch_size, 1, self.dim_in)

        # reconstruct the noise
        w_ = input_t - u_noiseless  # shape = (self.batch_size, 1, self.dim_in)

        # switch: after w_0, M receives only zeros (open loop, free response to the initial condition)
        if self.zero_input_after_w0 and self.t > 0:
            w_ = torch.zeros_like(w_)

        # apply REN or SSM
        output = self.emme.forward(w_)
        output = output * self.output_amplification  # shape = (self.batch_size, 1, self.dim_out)
        if self.output_saturation is not None:
            # applied before storing last_output: the noise reconstruction uses the saturated input
            output = self.output_saturation * torch.tanh(output / self.output_saturation)

        # update internal states
        self.last_input, self.last_output = input_t, output
        self.t += 1
        return output

    # setters and getters
    def get_parameter_shapes(self):
        if self.nn_type == 'SSM':
            raise ValueError("not implemented")
        return self.emme.get_parameter_shapes()

    def get_named_parameters(self):
        if self.nn_type == 'SSM':
            raise ValueError("not implemented")
        return self.emme.get_named_parameters()

    def get_parameters_as_vector(self):
        # TODO: implement without numpy
        return np.concatenate([p.detach().clone().cpu().numpy().flatten() for p in self.emme.parameters()])

    def set_parameter(self, name, value):
        if self.nn_type == 'SSM':
            print("This function might not work for SSMs.....")
        current_val = getattr(self.emme, name)
        value = torch.nn.Parameter(torch.tensor(value.reshape(current_val.shape)))
        setattr(self.emme, name, value)
        if self.nn_type == 'REN':
            self.emme._update_model_param()  # update dependent params

    def set_parameters(self, param_dict):
        for name, value in param_dict.items():
            self.set_parameter(name, value)

    def set_parameters_as_vector(self, value):
        # flatten vec if not batched
        if value.nelement()==self.num_params:
            value = value.flatten()

        if self.nn_type == 'SSM':
            print("This function might not work for SSMs.....")
        idx = 0
        idx_next = 0
        for name, shape in self.get_parameter_shapes().items():
            if len(shape) == 1:
                dim = shape
            elif len(shape) == 2:
                dim = shape[0] * shape[1]
            else:
                dim = shape[-1]*shape[-2]
            idx_next = idx + dim
            # select index
            if len(value.shape) == 1:
                value_tmp = value[idx:idx_next]
            elif len(value.shape) == 2:
                value_tmp = value[:, idx:idx_next]
            elif value.ndim == 3:
                value_tmp = value[:, :, idx:idx_next]
            else:
                raise AssertionError
            # set
            with torch.no_grad():
                self.set_parameter(name, value_tmp.reshape(shape))
            idx = idx_next
        assert idx_next == value.shape[-1]

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def fit(
        self, sys, train_dataloader, valid_data, lr, loss_fn, epochs, 
        log_epoch, logger, return_best, early_stopping, n_logs_no_change=None, tol_percentage=None,
        optimizer_state=None
    ):
        logger.info('\n------------ Begin training ------------')
    
        # Set up optimizer
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        if optimizer_state is not None:   # resume a previous training (moment estimates of Adam)
            optimizer.load_state_dict(optimizer_state)
        self.optimizer = optimizer        # kept to save its state after training

        # Initialize best valid loss and best parameters
        if return_best:
            best_valid_loss = 1e6
            best_params = self.state_dict()
        # Queue to store the last n_logs_no_change validation improvements
        if early_stopping:
            assert not (n_logs_no_change is None or tol_percentage is None), 'Early stopping requires n_logs_no_change and tol_percentage'  
            valid_imp_queue = [100]*n_logs_no_change   # Set to 100 to avoid stopping at the beginning

        # Record start time
        start_time = time.time()

        fitted = False
        try:
            # Train the controller
            for epoch in range(epochs + 1):
                train_loss_batch = 0    # Accumulate training loss over the batch
                for train_data_batch in train_dataloader:
                    optimizer.zero_grad()
                    # Sinkhorn DRO loss: replace each sample x by m perturbed samples z_j ~ Q_{x,eps}
                    if hasattr(loss_fn, 'perturb'):
                        train_data_batch = loss_fn.perturb(train_data_batch)
                    # Simulate over horizon steps
                    x_log, _, u_log = sys.rollout(controller=self, data=train_data_batch, train=True)
                    # Calculate loss of all rollouts in the batch
                    loss = loss_fn(x_log, u_log)
                    train_loss_batch += loss.item()
                    # Backpropagation and optimization step
                    loss.backward()
                    optimizer.step()

                # Log training information
                if epoch % log_epoch == 0:
                    msg = f'Epoch: {epoch} --- train loss: {loss.item():.2f}'
                    if return_best or early_stopping:
                        # Rollout the current controller on the validation data
                        with torch.no_grad():
                            x_log_valid, _, u_log_valid = sys.rollout(controller=self, data=valid_data, train=False)
                            # Calculate validation loss (nominal loss on unperturbed data for Sinkhorn DRO)
                            loss_valid = getattr(loss_fn, 'base_loss', loss_fn)(x_log_valid, u_log_valid)
                        msg += f' ---||--- validation loss: {loss_valid.item():.2f}'
                        # Compare with the best validation loss
                        imp = 100 * (best_valid_loss-loss_valid.item())/best_valid_loss # Valid loss improvement
                        if imp>0:
                            best_valid_loss = loss_valid.item()
                            if return_best:
                                best_params = copy.deepcopy(self.state_dict())  # Record state dict if best on valid
                                msg += ' (best so far)'
                        # Early stopping
                        if early_stopping:
                            # Add the current improvement to the queue
                            valid_imp_queue.pop(0)
                            valid_imp_queue.append(imp)
                            # Check if there is no improvement
                            if all([valid_imp_queue[i] <tol_percentage for i in range(n_logs_no_change)]):
                                msg += ' ---||--- early stopping'
                                fitted = True
                    elapsed_time = time.time() - start_time
                    msg += f' ---||--- elapsed time: {elapsed_time:.0f} s'
                    logger.info(msg)
                    if fitted:
                        break
        except Exception as e:
            logger.error(f'An error occurred during training: {e}')
            raise e

        # Set to best seen parameters during training
        if return_best:
            self.load_state_dict(best_params)