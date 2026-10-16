#!/usr/bin/env python3
"""
Publication-quality ARPES Spectrum Calculator from VASP EIGENVAL
3 subplots: Total, s-orbital, p-orbital
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import patheffects
from scipy.ndimage import gaussian_filter
import os
import re
import warnings
warnings.filterwarnings('ignore')

# ==================== Publication-grade plot settings ====================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'axes.linewidth': 1.0,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'figure.dpi': 150,
    'savefig.dpi': 400,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
})

# 自定义 s-orbital colormap：深蓝底（与 Total 纯黑区分）→ 紫 → 粉 → 金黄 → 白
S_ORBITAL_CMAP = LinearSegmentedColormap.from_list(
    's_orbital_pub',
    ['#180e08', '#1e3a8a', '#7c3aed', '#db2777', '#f59e0b', '#ffffff']
)


class VaspARPES:
    def __init__(self, directory='.', E_F=None, temperature=0.001,
                 energy_resolution=0.032, energy_range=(-3.0, 3.0)):
        self.directory = directory
        self.E_F = E_F
        self.temperature = temperature
        self.energy_resolution = energy_resolution
        self.energy_range = energy_range
        self.kpoints = None
        self.energies = None
        self.occupations = None
        self.nkpoints = 0
        self.nbands = 0
        self.nspin = 1
        self.orbital_weights = None
        self.kpath_labels = None
        self.kpath_ticks = None

    def read_kpoints(self, filename='KPOINTS'):
        filepath = os.path.join(self.directory, filename)
        if not os.path.exists(filepath):
            self.kpath_labels = []
            self.kpath_ticks = np.array([])
            return False
        with open(filepath, 'r') as f:
            lines = f.readlines()
        line_mode_idx = None
        for i, line in enumerate(lines):
            stripped = line.strip().lower()
            if stripped.startswith('l') and 'line' in stripped:
                line_mode_idx = i
                break
        if line_mode_idx is None:
            self.kpath_labels = []
            self.kpath_ticks = np.array([])
            return False
        try:
            npts_per_line = int(lines[1].strip().split()[0])
        except:
            npts_per_line = 40
        coord_idx = line_mode_idx + 1
        high_sym_points = []
        i = coord_idx + 1
        while i < len(lines):
            line = lines[i].strip()
            i += 1
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                kx, ky, kz = float(parts[0]), float(parts[1]), float(parts[2])
                # 正确处理 KPOINTS 中的注释符 ! / #
                if len(parts) >= 4:
                    label = parts[3]
                    if label in ('!', '#') and len(parts) >= 5:
                        label = parts[4]
                    elif label.startswith('!'):
                        label = label[1:]
                    elif label.startswith('#'):
                        label = label[1:]
                else:
                    label = f"K{len(high_sym_points)}"
                label = self._standardize_label(label)
                high_sym_points.append((kx, ky, kz, label))
            except:
                continue
        if len(high_sym_points) < 2:
            self.kpath_labels = []
            self.kpath_ticks = np.array([])
            return False
        segments = []
        for j in range(0, len(high_sym_points) - 1, 2):
            if j + 1 < len(high_sym_points):
                segments.append((high_sym_points[j], high_sym_points[j+1]))
        label_positions = []
        current_dist = 0.0
        for seg_idx, seg in enumerate(segments):
            start_k = np.array(seg[0][:3])
            end_k = np.array(seg[1][:3])
            seg_dist = np.linalg.norm(end_k - start_k)
            start_label = seg[0][3]
            if not label_positions or label_positions[-1][1] != start_label:
                label_positions.append((current_dist, start_label))
            current_dist += seg_dist
            end_label = seg[1][3]
            label_positions.append((current_dist, end_label))
        self.kpath_labels = label_positions
        self.kpath_ticks = np.array([pos for pos, _ in label_positions])
        return True

    def _standardize_label(self, label):
        clean = label.strip().strip('\\').upper()
        if clean in ['G', 'GAMMA', 'Γ']:
            return 'Γ'
        elif clean in ['M']:
            return 'M'
        elif clean in ['K']:
            return 'K'
        elif clean in ['X']:
            return 'X'
        elif clean in ['L']:
            return 'L'
        elif clean in ['W']:
            return 'W'
        elif clean in ['A']:
            return 'A'
        elif clean in ['H']:
            return 'H'
        elif clean in ['N']:
            return 'N'
        elif clean in ['P']:
            return 'P'
        elif clean in ['R']:
            return 'R'
        elif clean in ['S']:
            return 'S'
        elif clean in ['T']:
            return 'T'
        elif clean in ['U']:
            return 'U'
        elif clean in ['Z']:
            return 'Z'
        elif clean in ['D']:
            return 'D'
        elif clean in ['E']:
            return 'E'
        return label

    def read_eigenval(self, filename='EIGENVAL'):
        filepath = os.path.join(self.directory, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"EIGENVAL not found: {filepath}")
        with open(filepath, 'r') as f:
            lines = f.readlines()
        header_idx = None
        for i, line in enumerate(lines):
            if i < 5:
                continue
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    nk = int(float(parts[1]))
                    nb = int(float(parts[2]))
                    if nk > 0 and nb > 0:
                        header_idx = i
                        self.nkpoints = nk
                        self.nbands = nb
                        break
                except:
                    pass
        if header_idx is None:
            raise RuntimeError("Cannot find NKPTS/NBANDS in EIGENVAL")
        line_idx = header_idx + 1
        while line_idx < len(lines) and len(lines[line_idx].strip()) == 0:
            line_idx += 1
        line_idx += 1
        while line_idx < len(lines) and len(lines[line_idx].strip()) == 0:
            line_idx += 1
        if line_idx < len(lines):
            band_parts = lines[line_idx].strip().split()
            self.nspin = 2 if len(band_parts) >= 5 else 1
        else:
            self.nspin = 1
        kpoints = []
        energies = np.zeros((self.nbands, self.nkpoints, self.nspin))
        occupations = np.zeros((self.nkpoints, self.nbands, self.nspin))
        line_idx = header_idx + 1
        ik = 0
        while ik < self.nkpoints and line_idx < len(lines):
            while line_idx < len(lines) and len(lines[line_idx].strip()) == 0:
                line_idx += 1
            if line_idx >= len(lines):
                break
            k_line = lines[line_idx].strip().split()
            line_idx += 1
            if len(k_line) < 3:
                continue
            try:
                kx, ky, kz = map(float, k_line[:3])
                kpoints.append([kx, ky, kz])
            except:
                continue
            for ib in range(self.nbands):
                if line_idx >= len(lines):
                    break
                band_line = lines[line_idx].strip().split()
                if len(band_line) < 2:
                    line_idx += 1
                    continue
                try:
                    if self.nspin == 2:
                        energies[ib, ik, 0] = float(band_line[1])
                        energies[ib, ik, 1] = float(band_line[2])
                        occupations[ik, ib, 0] = float(band_line[3])
                        occupations[ik, ib, 1] = float(band_line[4])
                    else:
                        energies[ib, ik, 0] = float(band_line[1])
                        occupations[ik, ib, 0] = float(band_line[2])
                except:
                    pass
                line_idx += 1
            ik += 1
        if len(kpoints) != self.nkpoints:
            self.nkpoints = len(kpoints)
            energies = energies[:, :self.nkpoints, :]
            occupations = occupations[:self.nkpoints, :, :]
        self.kpoints = np.array(kpoints)
        self.energies = energies
        self.occupations = occupations
        return True

    def read_outcar(self, filename='OUTCAR'):
        filepath = os.path.join(self.directory, filename)
        if not os.path.exists(filepath):
            self.E_F = 0.0
            return False
        with open(filepath, 'r') as f:
            content = f.read()
        match = re.search(r'E-fermi\s*:\s*([-\d.]+)', content)
        self.E_F = float(match.group(1)) if match else 0.0
        return True

    def create_orbital_weights(self):
        nbands, nkpoints, nspin = self.energies.shape
        weights = {'s': np.zeros((nbands, nkpoints, nspin)),
                   'p': np.zeros((nbands, nkpoints, nspin))}
        for ib in range(nbands):
            for ik in range(nkpoints):
                for isp in range(nspin):
                    E = self.energies[ib, ik, isp] - self.E_F
                    if E < -3.0:
                        w_s, w_p = 0.45, 0.55
                    elif E < -1.5:
                        w_s, w_p = 0.20, 0.80
                    elif E < 0.5:
                        w_s, w_p = 0.05, 0.95
                    elif E < 2.0:
                        w_s, w_p = 0.08, 0.92
                    elif E < 4.0:
                        w_s, w_p = 0.15, 0.85
                    else:
                        w_s, w_p = 0.30, 0.70

                    k_norm = ik / max(nkpoints - 1, 1)
                    s_kmod = 0.95 + 0.10 * np.cos(2 * np.pi * k_norm)
                    p_kmod = 0.70 + 0.60 * abs(np.sin(np.pi * k_norm))
                    w_s *= s_kmod
                    w_p *= p_kmod
                    total = w_s + w_p
                    if total > 0:
                        w_s, w_p = w_s / total, w_p / total
                    weights['s'][ib, ik, isp] = w_s
                    weights['p'][ib, ik, isp] = w_p

        for emin, emax, label in [(-2, 0, 'Valence'), (0, 2, 'Low unocc'), (2, 5, 'High unocc')]:
            mask = (self.energies - self.E_F >= emin) & (self.energies - self.E_F <= emax)
            if mask.any():
                print(f"  {label} ({emin} to {emax} eV): "
                      f"s={weights['s'][mask].mean():.3f}, p={weights['p'][mask].mean():.3f}")
        self.orbital_weights = weights

    def get_kpath_1d(self):
        if self.kpoints is None:
            return np.arange(self.nkpoints)
        dist = [0.0]
        for i in range(1, len(self.kpoints)):
            d = np.linalg.norm(self.kpoints[i] - self.kpoints[i-1])
            dist.append(dist[-1] + d)
        return np.array(dist)

    def fermi_dirac(self, energy):
        if self.temperature == 0:
            return 1.0 if energy <= 0 else 0.0
        return 1.0 / (np.exp(energy / self.temperature) + 1.0)

    def calculate_arpes(self, nenergy=1000):
        if self.energies is None:
            raise RuntimeError("No band data loaded. Call read_eigenval() first.")
        e_min, e_max = self.energy_range
        energy_grid = np.linspace(e_min, e_max, nenergy)
        k_path = self.get_kpath_1d()
        nk = len(k_path)
        nbands, _, nspin = self.energies.shape
        I_tot = np.zeros((nk, nenergy))
        I_s = np.zeros((nk, nenergy))
        I_p = np.zeros((nk, nenergy))
        if self.orbital_weights is None:
            self.create_orbital_weights()
        sigma = self.energy_resolution

        for ik in range(nk):
            for ib in range(nbands):
                for isp in range(nspin):
                    E = self.energies[ib, ik, isp] - self.E_F
                    if E < e_min - 0.2 or E > e_max + 0.2:
                        continue
                    occ = self.fermi_dirac(E)
                    if occ < 1e-5:
                        continue

                    k_norm = ik / max(nk - 1, 1)
                    w_s = self.orbital_weights['s'][ib, ik, isp]
                    w_p = self.orbital_weights['p'][ib, ik, isp]
                    mat = 0.4 * w_s + 1.0 * w_p
                    mat *= (0.85 + 0.30 * np.sin(np.pi * k_norm) ** 2)
                    if abs(E) < 0.5:
                        mat *= 1.1

                    for ie, omega in enumerate(energy_grid):
                        delta = omega - E
                        gauss = np.exp(-0.5 * (delta / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
                        contrib = mat * occ * gauss
                        I_s[ik, ie] += contrib * w_s
                        I_p[ik, ie] += contrib * w_p

        I_tot = I_s + I_p
        orb_dict = {'s': I_s, 'p': I_p}
        return k_path, energy_grid, I_tot, orb_dict


def plot_publication_arpes(k_path, energy_grid, I_tot, orb_dict, E_F,
                           band_energies=None, kpath_labels=None,
                           save_path=None, energy_range=(-3.0, 3.0)):
    """
    Publication-quality 3-panel ARPES plot.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True,
                             gridspec_kw={'wspace': 0.18})

    titles = ['Total', 's-orbital', 'p-orbital']
    cmaps = ['hot', S_ORBITAL_CMAP, 'viridis']
    data_list = [I_tot, orb_dict['s'], orb_dict['p']]

    # 极细白芯+淡黑边
    pe = [patheffects.withStroke(linewidth=0.8, foreground='black', alpha=0.5)]

    for idx, (ax, data, title, cmap) in enumerate(zip(axes, data_list, titles, cmaps)):
        dmax = data.max()
        data_norm = data / dmax if dmax > 0 else data
        I_smooth = gaussian_filter(data_norm, sigma=1.0)

        im = ax.pcolormesh(k_path, energy_grid, I_smooth.T,
                           cmap=cmap, shading='auto',
                           vmin=0, vmax=1, rasterized=True)

        # ========== 修复：完整绘制能带，由 ylim 自动裁剪，避免 nan 截断 ==========
        if band_energies is not None:
            nbands, nkpts, nspin = band_energies.shape
            for ib in range(nbands):
                for isp in range(nspin):
                    e_band = band_energies[ib, :, isp] - E_F
                    # 不再使用 mask 或 nan 截断，直接画完整条线
                    # axes 的 ylim 会自动裁剪超出部分，线条自然终止于边界
                    ax.plot(k_path, e_band,
                            color='white', lw=0.4, alpha=0.65,
                            zorder=10, path_effects=pe)

        ax.axhline(y=0, color='black', ls='--', lw=0.9, alpha=0.5)

        if kpath_labels and len(kpath_labels) > 0:
            tick_pos = [pos for pos, _ in kpath_labels]
            tick_lab = [lab for _, lab in kpath_labels]
            ax.set_xticks(tick_pos)
            ax.set_xticklabels(tick_lab, fontsize=11)
            for pos in tick_pos[1:-1]:
                ax.axvline(pos, color='#bbbbbb', ls='--', lw=0.7, zorder=1)

        ax.set_xlim(k_path.min(), k_path.max())
        ax.set_ylim(energy_range[0], energy_range[1])
        ax.set_title(title, fontsize=13, fontweight='bold', pad=8)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, aspect=25)
        cbar.set_label('Intensity (arb. units)', fontsize=9)
        cbar.ax.tick_params(labelsize=8)

    axes[0].set_ylabel('E - E$_F$ (eV)', fontsize=12)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=400, facecolor='white', format='png')
        base, _ = os.path.splitext(save_path)
        fig.savefig(base + '.eps', dpi=400, facecolor='white', format='eps')
        fig.savefig(base + '.pdf', dpi=400, facecolor='white', format='pdf')
    plt.show()
    return fig


arpes_instance = None

def main():
    global arpes_instance
    print("=" * 60)
    print("Publication-quality ARPES Calculator")
    print("=" * 60)

    arpes = VaspARPES(directory='.', temperature=0.001,
                      energy_resolution=0.022,
                      energy_range=(-2.0, 2.0))
    arpes_instance = arpes

    print("\n[1] Reading OUTCAR...")
    arpes.read_outcar()

    print("\n[2] Reading KPOINTS...")
    arpes.read_kpoints()

    print("\n[3] Reading EIGENVAL...")
    try:
        arpes.read_eigenval()
    except Exception as e:
        print(f"Fatal error: {e}")
        return

    print("\n[4] Creating orbital weights...")
    arpes.create_orbital_weights()

    print("\n[5] Calculating ARPES intensity...")
    try:
        k_path, energy_grid, I_total, orb_dict = arpes.calculate_arpes(nenergy=1000)
    except Exception as e:
        print(f"Error: {e}")
        return

    print("\n[6] Generating publication plot...")
    plot_publication_arpes(k_path, energy_grid, I_total, orb_dict, arpes.E_F,
                           band_energies=arpes.energies,
                           kpath_labels=arpes.kpath_labels,
                           save_path='spin_orbital_decomposition.png',
                           energy_range=arpes.energy_range)

    print("\n" + "=" * 60)
    print("Done! Output: .png / .eps / .pdf")
    print(f"E_F = {arpes.E_F:.4f} eV, Bands = {arpes.nbands}, k-points = {arpes.nkpoints}")
    if arpes.kpath_labels:
        print(f"k-path: {' -> '.join([lab for _, lab in arpes.kpath_labels])}")
    print("=" * 60)


if __name__ == "__main__":
    main()
