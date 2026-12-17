import torch, os
from scipy.stats import multivariate_normal # TODO: use something compatible with tensors
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_trajectories(
    x, xbar, n_agents, text="", save=True, filename='', T=100,
    dots=False, circles=False, axis=False, min_dist=1, f=5,
    obstacle_centers=None, obstacle_covs=None,
    label='PB controller', x_prestab=None
):
    """
    Plot the closed-loop trajectories of the agents in the plane.

    Args:
        - x: trajectory with the PB controller, shape (time, state_dim). Solid line up to T, dotted after.
        - label: legend name of the controller that generated x (e.g. 'PB, trained network').
        - x_prestab: [Optional] trajectory with the pre-stabilizing controller only (u = 0),
          shape (time, state_dim). Dashed line up to T.
    """
    filename = filename if filename == '' else filename + '_'
    now = datetime.now()
    formatted_date = now.strftime('%m-%d-%H:%M')

    # fig = plt.figure(f)
    fig, ax = plt.subplots(figsize=(f,f))
    # plot obstacles
    if not obstacle_covs is None:
        assert not obstacle_centers is None
        yy, xx = np.meshgrid(np.linspace(-3, 3, 100), np.linspace(-3, 3, 100))
        zz = xx * 0
        for center, cov in zip(obstacle_centers, obstacle_covs):
            distr = multivariate_normal(
                cov=torch.diag(cov.flatten()).detach().clone().cpu().numpy(),
                mean=center.detach().clone().cpu().numpy().flatten()
            )
            for i in range(xx.shape[0]):
                for j in range(xx.shape[1]):
                    zz[i, j] += distr.pdf([xx[i, j], yy[i, j]])
        z_min, z_max = np.abs(zz).min(), np.abs(zz).max()
        ax.pcolormesh(xx, yy, zz, cmap='Greys', vmin=z_min, vmax=z_max, shading='gouraud')

    ax.set_title(text)
    colors = ['tab:blue', 'tab:orange']
    for i in range(n_agents):
        ax.plot(
            x[:T+1,4*i].detach().cpu(), x[:T+1,4*i+1].detach().cpu(),
            color=colors[i%2], linewidth=1
        )
        ax.plot(
            x[T:,4*i].detach().cpu(), x[T:,4*i+1].detach().cpu(),
            color='k', linewidth=0.1, linestyle='dotted', dashes=(3, 15)
        )
    if x_prestab is not None:
        for i in range(n_agents):
            ax.plot(
                x_prestab[:T+1, 4*i].detach().cpu(), x_prestab[:T+1, 4*i+1].detach().cpu(),
                color=colors[i%2], linewidth=1, linestyle='--', alpha=0.6
            )
    for i in range(n_agents):
        ax.plot(
            x[0,4*i].detach().cpu(), x[0,4*i+1].detach().cpu(),
            color=colors[i%2], marker='8'
        )
        ax.plot(
            xbar[4*i].detach().cpu(), xbar[4*i+1].detach().cpu(),
            color=colors[i%2], marker='*', markersize=10
        )

    if dots:
        for i in range(n_agents):
            for j in range(T):
                ax.plot(
                    x[j, 4*i].detach().cpu(), x[j, 4*i+1].detach().cpu(),
                    color=colors[i%2], marker='o'
                )
    if circles:
        for i in range(n_agents):
            r = min_dist/2
            circle = ax.Circle(
                (x[T, 4*i].detach().cpu(), x[T, 4*i+1].detach().cpu()),
                r, color=colors[i%2], alpha=0.5, zorder=10
            )
            ax.add_patch(circle)

    # legend: colors identify the agents, line styles identify the controller
    handles = [Line2D([], [], color=colors[i%2], linewidth=2, label='agent %i' % (i+1)) for i in range(n_agents)]
    handles.append(Line2D([], [], color='k', linewidth=1, label=label))
    if x_prestab is not None:
        handles.append(Line2D([], [], color='k', linewidth=1, linestyle='--', alpha=0.6,
                              label='pre-stabilizing only (u = 0)'))
    if x.shape[0] > T + 1:
        handles.append(Line2D([], [], color='k', linewidth=0.8, linestyle='dotted', label='%s, after t = %i' % (label, T)))
    handles.append(Line2D([], [], color='gray', marker='8', linestyle='none', label='start'))
    handles.append(Line2D([], [], color='gray', marker='*', markersize=10, linestyle='none', label='target'))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, frameon=False)

    ax.axes.xaxis.set_visible(axis)
    ax.axes.yaxis.set_visible(axis)
    if save:
        fig.savefig(
            os.path.join(BASE_DIR, 'experiments', 'robotsX', 'saved_results',
                filename+'_trajectories' + formatted_date +'.pdf'),
            format='pdf', bbox_inches='tight'
        )
    else:
        plt.show()
    plt.close(fig)

def plot_traj_vs_time(t_end, n_agents, x, u=None, text="", save=True, filename=''):
    filename = filename if filename=='' else filename+'_'
    now = datetime.now()
    formatted_date = now.strftime('%m-%d-%H:%M')
    t = torch.linspace(0,t_end-1, t_end)
    if u is not None:
        p = 3
    else:
        p = 2
    # same convention as plot_trajectories: color = agent, line style = component (x solid, y dashed)
    colors = ['tab:blue', 'tab:orange']
    fig = plt.figure(figsize=(4*p, 4))
    plt.subplot(1, p, 1)
    for i in range(n_agents):
        plt.plot(t, x[:,4*i].detach().cpu(), color=colors[i%2], linestyle='-')
        plt.plot(t, x[:,4*i+1].detach().cpu(), color=colors[i%2], linestyle='--')
    plt.xlabel(r'$t$')
    plt.title(r'position $x(t)$')
    plt.subplot(1, p, 2)
    for i in range(n_agents):
        plt.plot(t, x[:,4*i+2].detach().cpu(), color=colors[i%2], linestyle='-')
        plt.plot(t, x[:,4*i+3].detach().cpu(), color=colors[i%2], linestyle='--')
    plt.xlabel(r'$t$')
    plt.title(r'velocity $v(t)$')
    plt.suptitle(text, y=1.03)
    if p == 3:
        plt.subplot(1, 3, 3)
        for i in range(n_agents):
            plt.plot(t, u[:, 2*i].detach().cpu(), color=colors[i%2], linestyle='-')
            plt.plot(t, u[:, 2*i+1].detach().cpu(), color=colors[i%2], linestyle='--')
        plt.xlabel(r'$t$')
        plt.title(r'control input $u(t)$')
    # shared legend below the subplots
    handles = [Line2D([], [], color=colors[i%2], linewidth=2, label='agent %i' % (i+1)) for i in range(n_agents)]
    handles += [Line2D([], [], color='k', linestyle='-', label='x component'),
                Line2D([], [], color='k', linestyle='--', label='y component')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.06), ncol=len(handles), frameon=False)
    if save:
        plt.savefig(
            os.path.join(
                BASE_DIR, 'experiments', 'robotsX', 'saved_results',
                filename + text + '_x_u' + formatted_date + '.pdf'
            ),
            format='pdf', bbox_inches='tight'
        )
    else:
        plt.show()
    plt.close()
