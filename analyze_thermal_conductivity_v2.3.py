#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
热导率分析程序 v2.3
修正：mode_kappa 已经是 k-star 的总和，不需要再乘以 weight
新增：1) 对数坐标 2) 饼图多行布局 3) 统一y轴范围 4) 智能band index标注
"""

import os
import sys
import glob
import re
import numpy as np
from collections import OrderedDict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch

import h5py


class ThermalConductivityAnalyzer:
    def __init__(self, root_dir=".", output_dir="analysis_output",
                 t_min=100, t_max=1000):
        self.root_dir = os.path.abspath(root_dir)
        self.output_dir = os.path.join(self.root_dir, output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.t_min = t_min
        self.t_max = t_max

        self.materials_data = OrderedDict()
        self.materials_list = []

        self.colors = [
            '#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00',
            '#ffff33', '#a65628', '#f781bf', '#999999', '#66c2a5',
            '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854'
        ]
        self.markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']

    # ==================== 数据读取 ====================

    def _filter_temp(self, data_dict):
        temps = data_dict['temperature']
        mask = (temps >= self.t_min) & (temps <= self.t_max)
        filtered = {}
        for key, val in data_dict.items():
            if key == 'temperature':
                filtered[key] = val[mask]
            elif key in ('mesh', 'qpoint', 'weight', 'frequency',
                         'group_velocity', 'gv_by_gv'):
                filtered[key] = val
            elif isinstance(val, np.ndarray) and val.ndim >= 1                     and val.shape[0] == len(temps):
                filtered[key] = val[mask]
            else:
                filtered[key] = val
        return filtered

    def find_kappa_files(self, subdir):
        pattern = os.path.join(subdir, "kappa-m*.hdf5")
        files = glob.glob(pattern)
        result = []
        for f in files:
            basename = os.path.basename(f)
            match = re.match(r'kappa-m(\d+)(\d+)(\d+)\.hdf5', basename)
            if match:
                nx, ny, nz = int(match.group(1)), int(match.group(2)), int(match.group(3))
                result.append((f, (nx, ny, nz), basename))
        result.sort(key=lambda x: x[1][0]*x[1][1]*x[1][2], reverse=True)
        return result

    def read_thermalconductivity_dat(self, filepath):
        data = []
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                if len(parts) >= 7:
                    try:
                        data.append([float(p) for p in parts])
                    except ValueError:
                        continue
        if len(data) == 0:
            return None
        data = np.array(data)
        result = {
            'temperature': data[:, 0],
            'kappa': data[:, 1:7],
        }
        if data.shape[1] >= 8:
            result['kappa_iso'] = data[:, 7]
        else:
            result['kappa_iso'] = (data[:, 1] + data[:, 2] + data[:, 3]) / 3.0
        return result

    def read_kappa_hdf5(self, filepath):
        data = {}
        with h5py.File(filepath, 'r') as f:
            data['temperature'] = f['temperature'][:]
            data['kappa'] = f['kappa'][:]
            data['mesh'] = f['mesh'][:]
            data['weight'] = f['weight'][:]
            data['qpoint'] = f['qpoint'][:]
            data['frequency'] = f['frequency'][:]
            data['gamma'] = f['gamma'][:]
            data['group_velocity'] = f['group_velocity'][:]
            data['gv_by_gv'] = f['gv_by_gv'][:]
            data['heat_capacity'] = f['heat_capacity'][:]
            data['mode_kappa'] = f['mode_kappa'][:]

            if 'kappa_unit_conversion' in f:
                data['kappa_unit_conversion'] = f['kappa_unit_conversion'][()]
            else:
                data['kappa_unit_conversion'] = 1.0

            mesh = data['mesh']
            data['N_grid'] = int(mesh[0] * mesh[1] * mesh[2])

            gamma_safe = np.where(data['gamma'] > 1e-10, data['gamma'], 1e-10)
            data['lifetime'] = 1.0 / (4.0 * np.pi * gamma_safe)

            gv_norm = np.linalg.norm(data['group_velocity'], axis=2)
            data['mfp'] = gv_norm[np.newaxis, :, :] * data['lifetime']
            data['kappa_iso'] = (data['kappa'][:, 0] + data['kappa'][:, 1] + data['kappa'][:, 2]) / 3.0

        data = self._filter_temp(data)
        return data

    def scan_materials(self):
        print(f"扫描目录: {self.root_dir}")
        for item in sorted(os.listdir(self.root_dir)):
            subdir = os.path.join(self.root_dir, item)
            if not os.path.isdir(subdir) or item.startswith('.')                     or item == os.path.basename(self.output_dir):
                continue

            mat_name = item
            tc_file = os.path.join(subdir, "thermalconductivity.dat")
            hdf5_files = self.find_kappa_files(subdir)

            tc_data = None
            if os.path.exists(tc_file):
                tc_data = self.read_thermalconductivity_dat(tc_file)
                if tc_data is not None:
                    temps = tc_data['temperature']
                    mask = (temps >= self.t_min) & (temps <= self.t_max)
                    tc_data['temperature'] = temps[mask]
                    tc_data['kappa'] = tc_data['kappa'][mask]
                    tc_data['kappa_iso'] = tc_data['kappa_iso'][mask]

            hdf5_data = None
            mesh_info = None
            if hdf5_files:
                hdf5_path, mesh, basename = hdf5_files[0]
                try:
                    hdf5_data = self.read_kappa_hdf5(hdf5_path)
                    mesh_info = mesh
                except Exception as e:
                    print(f" [错误] 读取 {basename} 失败: {e}")
                    continue

            if hdf5_data is not None:
                self.materials_data[mat_name] = {
                    'name': mat_name,
                    'directory': subdir,
                    'thermalconductivity': tc_data,
                    'hdf5': hdf5_data,
                    'mesh': mesh_info
                }
                self.materials_list.append(mat_name)
                print(f" [OK] {mat_name} (mesh {mesh_info[0]}x{mesh_info[1]}x{mesh_info[2]}, N_grid={hdf5_data['N_grid']})")

        print(f"\n共发现 {len(self.materials_list)} 种材料: {self.materials_list}")
        return len(self.materials_list)

    # ==================== 辅助函数 ====================

    def _get_mode_kappa_iso(self, data):
        mk = data['mode_kappa']
        return (mk[:, :, :, 0] + mk[:, :, :, 1] + mk[:, :, :, 2]) / 3.0

    def _classify_modes(self, data):
        n_band = data['frequency'].shape[1]
        classification = {}
        for b in range(n_band):
            classification[b] = 'acoustic' if b < 3 else 'optical'
        return classification

    def _sum_mode_kappa(self, mode_kappa_array, N_grid):
        """
        mode_kappa 已经是 k-star 的总和，直接对不可约q点求和，然后除以 N_grid
        """
        return np.sum(mode_kappa_array) / N_grid

    def _get_band_xtick_labels(self, n_band):
        """智能生成band index标签，避免过多时重叠"""
        if n_band <= 20:
            step = 1
        elif n_band <= 40:
            step = 2
        elif n_band <= 80:
            step = 5
        elif n_band <= 160:
            step = 10
        else:
            step = max(1, n_band // 20)

        labels = [''] * n_band
        for b in range(0, n_band, step):
            labels[b] = str(b + 1)

        # 确保声学/光学边界可见
        if n_band > 3:
            labels[2] = '3'
            labels[3] = '4'
        return labels

    # ==================== 绘图函数 ====================

    def plot_kappa_comparison(self):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for i, mat in enumerate(self.materials_list):
            data = self.materials_data[mat]['hdf5']
            temps = data['temperature']
            kappa = data['kappa_iso']
            c = self.colors[i % len(self.colors)]
            m = self.markers[i % len(self.markers)]
            step = max(1, len(temps) // 10)
            axes[0].plot(temps, kappa, marker=m, markersize=3, markevery=step,
                        color=c, label=mat, linewidth=1.5)
            axes[1].semilogy(temps, kappa, marker=m, markersize=3, markevery=step,
                            color=c, label=mat, linewidth=1.5)

        for ax in axes:
            ax.set_xlabel('Temperature (K)', fontsize=12)
            ax.set_ylabel(r'$\kappa_{\mathrm{iso}}$ (W m$^{-1}$ K$^{-1}$)', fontsize=12)
            ax.legend(loc='upper right', fontsize=9)
            ax.set_xlim(self.t_min, self.t_max)
            ax.grid(True, alpha=0.3)

        axes[0].set_title('Lattice Thermal Conductivity', fontsize=13)
        axes[1].set_title('Lattice Thermal Conductivity (Log Scale)', fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '01_kappa_comparison.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(" -> 01_kappa_comparison.png")

    def plot_kappa_bar_chart(self, T_select=300):
        fig, ax = plt.subplots(figsize=(10, 6))
        kappa_vals, names, colors_list = [], [], []
        for i, mat in enumerate(self.materials_list):
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_select))
            kappa_vals.append(data['kappa_iso'][idx])
            names.append(mat)
            colors_list.append(self.colors[i])

        sorted_idx = np.argsort(kappa_vals)[::-1]
        kappa_vals = [kappa_vals[i] for i in sorted_idx]
        names = [names[i] for i in sorted_idx]
        colors_list = [colors_list[i] for i in sorted_idx]

        bars = ax.bar(range(len(names)), kappa_vals, color=colors_list,
                      edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel(r'$\kappa_{\mathrm{iso}}$ (W m$^{-1}$ K$^{-1}$)', fontsize=12)
        ax.set_title(f'Thermal Conductivity at T = {T_select} K', fontsize=13)
        ax.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, kappa_vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(kappa_vals)*0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir,
                    f'02_kappa_bar_T{T_select}K.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f" -> 02_kappa_bar_T{T_select}K.png")

    def analyze_phonon_properties(self):
        target_temps = [100, 300, 500, 700, 1000]
        for mat in self.materials_list:
            data = self.materials_data[mat]['hdf5']
            temps = data['temperature']
            freq = data['frequency']
            gamma = data['gamma']
            lifetime = data['lifetime']
            gv_norm = np.linalg.norm(data['group_velocity'], axis=2)
            cv = data['heat_capacity']
            mfp = data['mfp']

            fig = plt.figure(figsize=(18, 14))
            for ti, T in enumerate(target_temps):
                idx = np.argmin(np.abs(temps - T))
                if idx >= len(temps):
                    continue
                freq_flat = freq.flatten()
                valid = freq_flat > 0.1

                ax1 = fig.add_subplot(5, 5, ti*5 + 1)
                ax1.semilogy(freq_flat[valid], lifetime[idx].flatten()[valid],
                            'o', markersize=2, alpha=0.5, color=self.colors[0])
                ax1.set_xlabel('Freq (THz)', fontsize=8)
                ax1.set_ylabel('Lifetime (ps)', fontsize=8)
                ax1.set_title(f'{mat} T={T}K\nLifetime', fontsize=9)
                ax1.grid(True, alpha=0.3)

                ax2 = fig.add_subplot(5, 5, ti*5 + 2)
                ax2.plot(freq_flat[valid], gv_norm.flatten()[valid],
                        'o', markersize=2, alpha=0.5, color=self.colors[1])
                ax2.set_xlabel('Freq (THz)', fontsize=8)
                ax2.set_ylabel('|v| (THz·Å)', fontsize=8)
                ax2.set_title(f'T={T}K Group Velocity', fontsize=9)
                ax2.grid(True, alpha=0.3)

                ax3 = fig.add_subplot(5, 5, ti*5 + 3)
                ax3.plot(freq_flat[valid], cv[idx].flatten()[valid]*1e23,
                        'o', markersize=2, alpha=0.5, color=self.colors[2])
                ax3.set_xlabel('Freq (THz)', fontsize=8)
                ax3.set_ylabel(r'C ($\times 10^{23}$ eV/K)', fontsize=8)
                ax3.set_title(f'T={T}K Heat Capacity', fontsize=9)
                ax3.grid(True, alpha=0.3)

                ax4 = fig.add_subplot(5, 5, ti*5 + 4)
                ax4.plot(freq_flat[valid], gamma[idx].flatten()[valid],
                        'o', markersize=2, alpha=0.5, color=self.colors[3])
                ax4.set_xlabel('Freq (THz)', fontsize=8)
                ax4.set_ylabel(r'$\Gamma$ (THz)', fontsize=8)
                ax4.set_title(f'T={T}K Linewidth', fontsize=9)
                ax4.grid(True, alpha=0.3)

                ax5 = fig.add_subplot(5, 5, ti*5 + 5)
                ax5.semilogy(freq_flat[valid], mfp[idx].flatten()[valid],
                            'o', markersize=2, alpha=0.5, color=self.colors[4])
                ax5.set_xlabel('Freq (THz)', fontsize=8)
                ax5.set_ylabel('MFP (Å)', fontsize=8)
                ax5.set_title(f'T={T}K MFP', fontsize=9)
                ax5.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir,
                        f'03_phonon_properties_{mat}.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f" -> 03_phonon_properties_{mat}.png")

    def plot_lifetime_distribution(self):
        for mat in self.materials_list:
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - 300))
            freq_flat = data['frequency'].flatten()
            lifetime_flat = data['lifetime'][idx].flatten()
            valid = (freq_flat > 0.1) & (lifetime_flat > 1e-6) & (lifetime_flat < 1e6)
            x, y = freq_flat[valid], lifetime_flat[valid]

            fig, ax = plt.subplots(figsize=(8, 6))
            h, xedges, yedges = np.histogram2d(x, np.log10(y), bins=80)
            extent = [xedges[0], xedges[-1], 10**yedges[0], 10**yedges[-1]]
            im = ax.imshow(h.T, origin='lower', extent=extent, aspect='auto',
                          cmap='jet', norm=LogNorm(vmin=1, vmax=h.max()))
            ax.set_yscale('log')
            ax.set_xlabel('Phonon Frequency (THz)', fontsize=12)
            ax.set_ylabel('Phonon Lifetime (ps)', fontsize=12)
            ax.set_title(f'{mat}: Lifetime Distribution at 300K', fontsize=13)
            plt.colorbar(im, ax=ax, label='Mode Density')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir,
                        f'04_lifetime_distribution_{mat}.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f" -> 04_lifetime_distribution_{mat}.png")

    def analyze_mode_contributions(self):
        for mat in self.materials_list:
            data = self.materials_data[mat]['hdf5']
            temps = data['temperature']
            freq = data['frequency']
            mode_kappa_iso = self._get_mode_kappa_iso(data)
            n_temp, n_q, n_band = mode_kappa_iso.shape
            N_grid = data['N_grid']
            classification = self._classify_modes(data)

            target_temps = [100, 300, 500, 700, 1000]
            band_labels = self._get_band_xtick_labels(n_band)

            # ===== 图1: 各band贡献柱状图 =====
            fig, axes = plt.subplots(2, 3, figsize=(16, 10))
            axes = axes.flatten()

            for ti, T in enumerate(target_temps):
                idx = np.argmin(np.abs(temps - T))
                if idx >= n_temp:
                    continue
                mk = mode_kappa_iso[idx]  # (n_q, n_band)

                band_contrib = np.zeros(n_band)
                for b in range(n_band):
                    band_contrib[b] = np.sum(mk[:, b]) / N_grid

                total = np.sum(band_contrib)
                band_contrib_norm = band_contrib / total * 100 if total > 0 else band_contrib

                ax = axes[ti]
                colors_band = ['#e41a1c' if classification[b] == 'acoustic' else '#377eb8'
                               for b in range(n_band)]
                ax.bar(range(n_band), band_contrib_norm, color=colors_band,
                       edgecolor='black', linewidth=0.3, alpha=0.8)
                ax.axvline(x=2.5, color='black', linestyle='--', linewidth=1.5)
                ax.set_xlabel('Band Index', fontsize=10)
                ax.set_ylabel('Contribution (%)', fontsize=10)
                ax.set_title(f'{mat} T={T}K\nTotal={total:.2f} W/m/K', fontsize=10)
                ax.grid(True, alpha=0.3, axis='y')
                ax.set_xticks(range(n_band))
                ax.set_xticklabels(band_labels, fontsize=7, rotation=90)

                legend_elements = [
                    Patch(facecolor='#e41a1c', label='Acoustic'),
                    Patch(facecolor='#377eb8', label='Optical')
                ]
                ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

            # 累计贡献 (300K)
            ax = axes[-1]
            T_idx = np.argmin(np.abs(temps - 300))
            mk = mode_kappa_iso[T_idx]
            band_contrib = np.array([np.sum(mk[:, b]) / N_grid for b in range(n_band)])
            cumsum = np.cumsum(band_contrib) / np.sum(band_contrib) * 100
            ax.plot(range(n_band), cumsum, 'o-', color='red', linewidth=2, markersize=4)
            ax.axvline(x=2.5, color='black', linestyle='--', linewidth=1.5)
            ax.set_xlabel('Band Index', fontsize=10)
            ax.set_ylabel('Cumulative Contribution (%)', fontsize=10)
            ax.set_title(f'{mat} Cumulative at 300K', fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 105)
            ax.set_xticks(range(n_band))
            ax.set_xticklabels(band_labels, fontsize=7, rotation=90)

            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir,
                        f'05_mode_contribution_band_{mat}.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f" -> 05_mode_contribution_band_{mat}.png")

            # ===== 图2: 按频率的声学/光学贡献 + 累计曲线 =====
            fig2, axes2 = plt.subplots(2, 3, figsize=(16, 10))
            axes2 = axes2.flatten()

            # 先遍历所有温度，计算全局最大y值（绝对值），用于统一y轴
            global_max = 0.0
            all_bin_data = []

            for ti, T in enumerate(target_temps):
                idx = np.argmin(np.abs(temps - T))
                if idx >= n_temp:
                    all_bin_data.append(None)
                    continue
                mk_flat = mode_kappa_iso[idx].flatten()
                freq_flat = freq.flatten()

                n_bins = 40
                freq_bins = np.linspace(freq_flat.min(), freq_flat.max(), n_bins + 1)
                bin_centers = (freq_bins[:-1] + freq_bins[1:]) / 2

                bin_acoustic = np.zeros(n_bins)
                bin_optical = np.zeros(n_bins)

                for i in range(n_bins):
                    mask = (freq_flat >= freq_bins[i]) & (freq_flat < freq_bins[i+1])
                    if not np.any(mask):
                        continue
                    indices = np.where(mask)[0]
                    for idx_flat in indices:
                        b_idx = idx_flat % n_band
                        val = mk_flat[idx_flat] / N_grid
                        if classification[b_idx] == 'acoustic':
                            bin_acoustic[i] += val
                        else:
                            bin_optical[i] += val

                total = np.sum(bin_acoustic) + np.sum(bin_optical)
                all_bin_data.append((bin_centers, bin_acoustic, bin_optical, total, freq_bins))
                global_max = max(global_max, max(np.max(bin_acoustic), np.max(bin_optical)))

            # 绘制前5个子图，统一y轴范围
            for ti, T in enumerate(target_temps):
                ax = axes2[ti]
                if all_bin_data[ti] is None:
                    ax.set_visible(False)
                    continue
                bin_centers, bin_acoustic, bin_optical, total, freq_bins = all_bin_data[ti]
                width = freq_bins[1] - freq_bins[0]
                ax.bar(bin_centers, bin_acoustic, width=width, color='#e41a1c',
                       edgecolor='black', linewidth=0.3, alpha=0.8, label='Acoustic')
                ax.bar(bin_centers, bin_optical, width=width, color='#377eb8',
                       edgecolor='black', linewidth=0.3, alpha=0.8,
                       bottom=bin_acoustic, label='Optical')
                ax.set_xlabel('Frequency (THz)', fontsize=10)
                ax.set_ylabel(r'$\kappa$ (W m$^{-1}$ K$^{-1}$)', fontsize=10)
                ax.set_title(f'{mat} T={T}K\nTotal={total:.2f} W/m/K', fontsize=10)
                ax.grid(True, alpha=0.3, axis='y')
                ax.legend(loc='upper right', fontsize=8)
                # 统一y轴范围
                ax.set_ylim(0, global_max * 1.15)

            # 累计曲线: Acoustic / Optical / Total
            ax = axes2[-1]
            T_idx = np.argmin(np.abs(temps - 300))
            mk_flat = mode_kappa_iso[T_idx].flatten()
            freq_flat = freq.flatten()
            sorted_indices = np.argsort(freq_flat)

            mk_acoustic = np.zeros_like(mk_flat)
            mk_optical = np.zeros_like(mk_flat)
            for idx_flat in range(len(mk_flat)):
                b_idx = idx_flat % n_band
                if classification[b_idx] == 'acoustic':
                    mk_acoustic[idx_flat] = mk_flat[idx_flat] / N_grid
                else:
                    mk_optical[idx_flat] = mk_flat[idx_flat] / N_grid

            total_sum = np.sum(mk_acoustic) + np.sum(mk_optical)
            cumsum_total = np.cumsum(mk_flat[sorted_indices] / N_grid) / total_sum * 100
            cumsum_acoustic = np.cumsum(mk_acoustic[sorted_indices]) / total_sum * 100
            cumsum_optical = np.cumsum(mk_optical[sorted_indices]) / total_sum * 100

            ax.plot(freq_flat[sorted_indices], cumsum_total, '-', color='black',
                    linewidth=2, label='Total')
            ax.plot(freq_flat[sorted_indices], cumsum_acoustic, '--', color='#e41a1c',
                    linewidth=2, label='Acoustic')
            ax.plot(freq_flat[sorted_indices], cumsum_optical, '--', color='#377eb8',
                    linewidth=2, label='Optical')
            ax.set_xlabel('Frequency (THz)', fontsize=10)
            ax.set_ylabel('Cumulative Contribution (%)', fontsize=10)
            ax.set_title(f'{mat} Cumulative at 300K', fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 105)
            ax.legend(fontsize=9)

            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir,
                        f'06_mode_contribution_freq_{mat}.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f" -> 06_mode_contribution_freq_{mat}.png")

    def plot_mode_heatmap(self):
        for mat in self.materials_list:
            data = self.materials_data[mat]['hdf5']
            temps = data['temperature']
            mode_kappa_iso = self._get_mode_kappa_iso(data)
            n_temp, n_q, n_band = mode_kappa_iso.shape
            N_grid = data['N_grid']
            classification = self._classify_modes(data)

            band_kappa = np.zeros((n_temp, n_band))
            for ti in range(n_temp):
                for b in range(n_band):
                    band_kappa[ti, b] = np.sum(mode_kappa_iso[ti, :, b]) / N_grid

            fig_width = max(10, n_band * 0.4)
            fig_height = 7

            fig, ax = plt.subplots(figsize=(fig_width, fig_height))
            vmax = band_kappa.max()
            vmin = max(band_kappa.min(), vmax * 1e-6)

            im = ax.imshow(band_kappa.T, origin='lower', aspect='auto', cmap='hot',
                          norm=LogNorm(vmin=vmin, vmax=vmax),
                          extent=[temps[0], temps[-1], -0.5, n_band - 0.5])

            ax.axhline(y=2.5, color='cyan', linestyle='--', linewidth=2)
            ax.text(temps[-1] - (temps[-1]-temps[0])*0.05, 1.2, 'Acoustic',
                    color='cyan', fontsize=11, ha='right', va='center', fontweight='bold')
            ax.text(temps[-1] - (temps[-1]-temps[0])*0.05, n_band/2 + 1.5, 'Optical',
                    color='cyan', fontsize=11, ha='right', va='center', fontweight='bold')

            ax.set_xlabel('Temperature (K)', fontsize=12)
            ax.set_ylabel('Band Index (Vibrational Mode)', fontsize=12)
            ax.set_title(f'{mat}: Mode Contribution Heatmap', fontsize=13)

            # 智能y轴标签
            band_labels = self._get_band_xtick_labels(n_band)
            ax.set_yticks(range(n_band))
            ax.set_yticklabels(band_labels, fontsize=8)

            cbar = plt.colorbar(im, ax=ax, pad=0.02)
            cbar.set_label(r'$\kappa_{\lambda}$ (W m$^{-1}$ K$^{-1}$)', fontsize=10)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir,
                        f'07_mode_heatmap_band_{mat}.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f" -> 07_mode_heatmap_band_{mat}.png")

            # 声学/光学汇总heatmap
            fig2, ax2 = plt.subplots(figsize=(10, 5))
            ao_kappa = np.zeros((n_temp, 2))
            for ti in range(n_temp):
                for b in range(n_band):
                    val = np.sum(mode_kappa_iso[ti, :, b]) / N_grid
                    if classification[b] == 'acoustic':
                        ao_kappa[ti, 0] += val
                    else:
                        ao_kappa[ti, 1] += val

            vmax2 = ao_kappa.max()
            vmin2 = max(ao_kappa.min(), vmax2 * 1e-6)
            im2 = ax2.imshow(ao_kappa.T, origin='lower', aspect='auto', cmap='hot',
                           norm=LogNorm(vmin=vmin2, vmax=vmax2),
                           extent=[temps[0], temps[-1], -0.5, 1.5])
            ax2.set_yticks([0, 1])
            ax2.set_yticklabels(['Acoustic', 'Optical'], fontsize=11)
            ax2.set_xlabel('Temperature (K)', fontsize=12)
            ax2.set_ylabel('Branch Type', fontsize=12)
            ax2.set_title(f'{mat}: Acoustic vs Optical Heatmap', fontsize=13)
            cbar2 = plt.colorbar(im2, ax=ax2, pad=0.02)
            cbar2.set_label(r'$\kappa$ (W m$^{-1}$ K$^{-1}$)', fontsize=10)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir,
                        f'07b_mode_heatmap_ao_{mat}.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f" -> 07b_mode_heatmap_ao_{mat}.png")

    def plot_pie_chart(self):
        T_target = 300
        n_mats = len(self.materials_list)

        # 自动计算行列数，避免横纵比例失调
        if n_mats <= 3:
            nrows, ncols = 1, n_mats
        elif n_mats <= 6:
            nrows, ncols = 2, 3
        elif n_mats <= 9:
            nrows, ncols = 3, 3
        elif n_mats <= 12:
            nrows, ncols = 3, 4
        else:
            ncols = 4
            nrows = (n_mats + ncols - 1) // ncols

        fig, axes = plt.subplots(nrows, ncols,
                                  figsize=(4.5*ncols, 4*nrows))
        if n_mats == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for i, mat in enumerate(self.materials_list):
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            mode_kappa_iso = self._get_mode_kappa_iso(data)
            N_grid = data['N_grid']
            classification = self._classify_modes(data)
            n_band = mode_kappa_iso.shape[2]

            acoustic_sum = sum(
                np.sum(mode_kappa_iso[idx, :, b]) / N_grid
                for b in range(n_band) if classification[b] == 'acoustic'
            )
            optical_sum = sum(
                np.sum(mode_kappa_iso[idx, :, b]) / N_grid
                for b in range(n_band) if classification[b] == 'optical'
            )
            total = acoustic_sum + optical_sum

            sizes = [acoustic_sum/total*100, optical_sum/total*100]
            labels = [
                f'Acoustic\n{acoustic_sum/total*100:.1f}%\n({acoustic_sum:.2f} W/m/K)',
                f'Optical\n{optical_sum/total*100:.1f}%\n({optical_sum:.2f} W/m/K)'
            ]
            colors_pie = ['#e41a1c', '#377eb8']
            explode = (0.05, 0)

            ax = axes[i]
            ax.pie(sizes, explode=explode, labels=labels, colors=colors_pie,
                   autopct='', startangle=90,
                   wedgeprops=dict(edgecolor='black', linewidth=1))
            ax.set_title(f'{mat}\nT={T_target}K, Total={total:.2f}', fontsize=11)

        # 隐藏多余的子图
        for j in range(n_mats, len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir,
                    f'08_pie_acoustic_optical_T{T_target}K.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(f" -> 08_pie_acoustic_optical_T{T_target}K.png")

        # 所有材料对比柱状图
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        acoustic_vals, optical_vals, names = [], [], []
        for mat in self.materials_list:
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            mode_kappa_iso = self._get_mode_kappa_iso(data)
            N_grid = data['N_grid']
            classification = self._classify_modes(data)
            n_band = mode_kappa_iso.shape[2]

            a_sum = sum(
                np.sum(mode_kappa_iso[idx, :, b]) / N_grid
                for b in range(n_band) if classification[b] == 'acoustic'
            )
            o_sum = sum(
                np.sum(mode_kappa_iso[idx, :, b]) / N_grid
                for b in range(n_band) if classification[b] == 'optical'
            )
            acoustic_vals.append(a_sum)
            optical_vals.append(o_sum)
            names.append(mat)

        x = np.arange(len(names))
        width = 0.35
        ax2.bar(x - width/2, acoustic_vals, width, label='Acoustic',
                color='#e41a1c', edgecolor='black')
        ax2.bar(x + width/2, optical_vals, width, label='Optical',
                color='#377eb8', edgecolor='black')
        ax2.set_xticks(x)
        ax2.set_xticklabels(names, rotation=45, ha='right')
        ax2.set_ylabel(r'$\kappa$ (W m$^{-1}$ K$^{-1}$)', fontsize=12)
        ax2.set_title(f'Acoustic vs Optical Contribution at T={T_target}K', fontsize=13)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir,
                    f'08b_bar_acoustic_optical_T{T_target}K.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(f" -> 08b_bar_acoustic_optical_T{T_target}K.png")

    def plot_combined_comparison(self):
        T_target = 300
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))

        ax = axes[0, 0]
        kappa_300 = []
        for i, mat in enumerate(self.materials_list):
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            kappa_300.append(data['kappa_iso'][idx])
        ax.bar(range(len(self.materials_list)), kappa_300,
               color=[self.colors[i] for i in range(len(self.materials_list))],
               edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(self.materials_list)))
        ax.set_xticklabels(self.materials_list, rotation=45, ha='right')
        ax.set_ylabel(r'$\kappa$ (W/m/K)')
        ax.set_title(f'κ at {T_target}K')
        ax.grid(True, alpha=0.3, axis='y')

        ax = axes[0, 1]
        tau_avg = []
        for mat in self.materials_list:
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            tau = data['lifetime'][idx].flatten()
            tau_avg.append(np.mean(tau[tau > 1e-6]))
        ax.bar(range(len(self.materials_list)), tau_avg,
               color=[self.colors[i] for i in range(len(self.materials_list))],
               edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(self.materials_list)))
        ax.set_xticklabels(self.materials_list, rotation=45, ha='right')
        ax.set_ylabel('Lifetime (ps)')
        ax.set_title(f'Avg Lifetime at {T_target}K')
        ax.grid(True, alpha=0.3, axis='y')

        ax = axes[0, 2]
        gv_avg = []
        for mat in self.materials_list:
            gv = np.linalg.norm(self.materials_data[mat]['hdf5']['group_velocity'],
                                axis=2).flatten()
            gv_avg.append(np.mean(gv))
        ax.bar(range(len(self.materials_list)), gv_avg,
               color=[self.colors[i] for i in range(len(self.materials_list))],
               edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(self.materials_list)))
        ax.set_xticklabels(self.materials_list, rotation=45, ha='right')
        ax.set_ylabel('|v| (THz·Å)')
        ax.set_title('Average Group Velocity')
        ax.grid(True, alpha=0.3, axis='y')

        ax = axes[1, 0]
        cv_avg = []
        for mat in self.materials_list:
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            cv = data['heat_capacity'][idx].flatten()
            cv_avg.append(np.mean(cv) * 1e23)
        ax.bar(range(len(self.materials_list)), cv_avg,
               color=[self.colors[i] for i in range(len(self.materials_list))],
               edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(self.materials_list)))
        ax.set_xticklabels(self.materials_list, rotation=45, ha='right')
        ax.set_ylabel(r'C ($\times 10^{23}$ eV/K)')
        ax.set_title(f'Avg C at {T_target}K')
        ax.grid(True, alpha=0.3, axis='y')

        ax = axes[1, 1]
        mfp_avg = []
        for mat in self.materials_list:
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            mfp = data['mfp'][idx].flatten()
            mfp_avg.append(np.mean(mfp[mfp > 1e-6]))
        ax.bar(range(len(self.materials_list)), mfp_avg,
               color=[self.colors[i] for i in range(len(self.materials_list))],
               edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(self.materials_list)))
        ax.set_xticklabels(self.materials_list, rotation=45, ha='right')
        ax.set_ylabel('MFP (Å)')
        ax.set_title(f'Avg MFP at {T_target}K')
        ax.grid(True, alpha=0.3, axis='y')

        ax = axes[1, 2]
        for i, mat in enumerate(self.materials_list):
            freq = self.materials_data[mat]['hdf5']['frequency'].flatten()
            ax.hist(freq, bins=30, alpha=0.5, color=self.colors[i],
                    label=mat, density=True)
        ax.set_xlabel('Frequency (THz)')
        ax.set_ylabel('Density')
        ax.set_title('Phonon DOS Comparison')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '09_combined_comparison.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(" -> 09_combined_comparison.png")

    def find_extremes(self):
        T_target = 300
        kappa_dict = {}
        for mat in self.materials_list:
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            kappa_dict[mat] = data['kappa_iso'][idx]
        sorted_mats = sorted(kappa_dict.items(), key=lambda x: x[1])
        n = len(sorted_mats)
        extremes = {
            'lowest': {'name': sorted_mats[0][0], 'kappa': sorted_mats[0][1]},
            'middle': {'name': sorted_mats[n//2][0], 'kappa': sorted_mats[n//2][1]},
            'highest': {'name': sorted_mats[-1][0], 'kappa': sorted_mats[-1][1]}
        }
        print(f"\n{'='*60}")
        print(f"热导率排名 (T={T_target}K):")
        print(f" 最高: {extremes['highest']['name']:20s} κ = {extremes['highest']['kappa']:.3f} W/m/K")
        print(f" 中间: {extremes['middle']['name']:20s} κ = {extremes['middle']['kappa']:.3f} W/m/K")
        print(f" 最低: {extremes['lowest']['name']:20s} κ = {extremes['lowest']['kappa']:.3f} W/m/K")
        print(f"{'='*60}")
        return extremes

    def plot_extreme_comparison(self, extremes):
        T_target = 300
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        keys = ['highest', 'middle', 'lowest']
        labels = ['', '', '']
        line_styles = ['-', '--', ':']

        ax = axes[0, 0]
        for key, label, ls in zip(keys, labels, line_styles):
            mat = extremes[key]['name']
            data = self.materials_data[mat]['hdf5']
            ax.semilogy(data['temperature'], data['kappa_iso'], ls, linewidth=2,
                    label=f"{mat}")
        ax.set_xlabel('T (K)')
        ax.set_ylabel(r'$\kappa_{\mathrm{iso}}$ (W/m/K)')
        ax.set_title('Thermal Conductivity vs T')
        ax.legend()
        ax.grid(True, alpha=0.3, which='both')
        # 设置对数刻度范围
        ax.set_ylim(1e-2, 1e4)

        ax = axes[0, 1]
        for key, label, ls in zip(keys, labels, line_styles):
            mat = extremes[key]['name']
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            tau = data['lifetime'][idx].flatten()
            freq = data['frequency'].flatten()
            valid = (freq > 0.1) & (tau > 1e-6)
            ax.semilogy(freq[valid], tau[valid], 'o', markersize=2, alpha=0.4,
                       label=f"{mat}")
        ax.set_xlabel('Freq (THz)'); ax.set_ylabel('Lifetime (ps)')
        ax.set_title(f'Lifetime at {T_target}K'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[0, 2]
        for key, label, ls in zip(keys, labels, line_styles):
            mat = extremes[key]['name']
            data = self.materials_data[mat]['hdf5']
            gv = np.linalg.norm(data['group_velocity'], axis=2).flatten()
            freq = data['frequency'].flatten()
            valid = freq > 0.1
            ax.plot(freq[valid], gv[valid], 'o', markersize=2, alpha=0.4,
                   label=f"{mat}")
        ax.set_xlabel('Freq (THz)'); ax.set_ylabel('|v| (THz·Å)')
        ax.set_title('Group Velocity'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        for key, label, ls in zip(keys, labels, line_styles):
            mat = extremes[key]['name']
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            cv = data['heat_capacity'][idx].flatten()
            freq = data['frequency'].flatten()
            valid = freq > 0.1
            ax.plot(freq[valid], cv[valid]*1e23, 'o', markersize=2, alpha=0.4,
                   label=f"{mat}")
        ax.set_xlabel('Freq (THz)'); ax.set_ylabel(r'C ($\times 10^{23}$ eV/K)')
        ax.set_title(f'Heat Capacity at {T_target}K'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        for key, label, ls in zip(keys, labels, line_styles):
            mat = extremes[key]['name']
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            mfp = data['mfp'][idx].flatten()
            freq = data['frequency'].flatten()
            valid = (freq > 0.1) & (mfp > 1e-6)
            ax.semilogy(freq[valid], mfp[valid], 'o', markersize=2, alpha=0.4,
                       label=f"{mat}")
        ax.set_xlabel('Freq (THz)'); ax.set_ylabel('MFP (Å)')
        ax.set_title(f'MFP at {T_target}K'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[1, 2]
        for key, label, ls in zip(keys, labels, line_styles):
            mat = extremes[key]['name']
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            mode_kappa_iso = self._get_mode_kappa_iso(data)
            mk = mode_kappa_iso[idx].flatten()
            freq_flat = data['frequency'].flatten()
            N_grid = data['N_grid']
            n_band = mode_kappa_iso.shape[2]
            n_bins = 30
            fb = np.linspace(freq_flat.min(), freq_flat.max(), n_bins + 1)
            bc = (fb[:-1] + fb[1:]) / 2
            contrib = np.zeros(n_bins)
            for i in range(n_bins):
                mask = (freq_flat >= fb[i]) & (freq_flat < fb[i+1])
                contrib[i] = np.sum(mk[mask]) / N_grid
            ax.semilogy(bc, contrib, ls, linewidth=2, label=f"{mat}")
        ax.set_xlabel('Freq (THz)')
        ax.set_ylabel(r'$\kappa_{\lambda}$ (W/m/K)')
        ax.set_title(f'Mode Contribution at {T_target}K')
        ax.legend()
        ax.grid(True, alpha=0.3, which='both')
        ax.set_ylim(1e-5, 1e2)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '10_extreme_comparison.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(" -> 10_extreme_comparison.png")

    def analyze_factors(self, extremes):
        T_target = 300
        print(f"\n{'='*60}")
        print("影响热导率的因素定量分析")
        print(f"{'='*60}")
        for key in ['highest', 'middle', 'lowest']:
            mat = extremes[key]['name']
            data = self.materials_data[mat]['hdf5']
            idx = np.argmin(np.abs(data['temperature'] - T_target))
            kappa = data['kappa_iso'][idx]
            tau = data['lifetime'][idx]
            gv = np.linalg.norm(data['group_velocity'], axis=2)
            cv = data['heat_capacity'][idx]
            mfp = data['mfp'][idx]
            mode_kappa_iso = self._get_mode_kappa_iso(data)
            N_grid = data['N_grid']
            classification = self._classify_modes(data)
            n_band = mode_kappa_iso.shape[2]

            tau_mean = np.mean(tau[tau > 1e-6])
            gv_mean = np.mean(gv)
            cv_mean = np.mean(cv)
            mfp_mean = np.mean(mfp[mfp > 1e-6])

            acoustic = sum(
                np.sum(mode_kappa_iso[idx, :, b]) / N_grid
                for b in range(n_band) if classification[b] == 'acoustic'
            )
            optical = sum(
                np.sum(mode_kappa_iso[idx, :, b]) / N_grid
                for b in range(n_band) if classification[b] == 'optical'
            )
            total = acoustic + optical

            print(f"\n{mat} ({key} κ = {kappa:.3f} W/m/K):")
            print(f" 平均声子寿命: {tau_mean:.3f} ps")
            print(f" 平均群速度: {gv_mean:.3f} THz·Å")
            print(f" 平均热容: {cv_mean*1e23:.3f} ×10^23 eV/K")
            print(f" 平均MFP: {mfp_mean:.3f} Å")
            print(f" 声学支贡献: {acoustic:.3f} W/m/K ({acoustic/total*100:.1f}%)")
            print(f" 光学支贡献: {optical:.3f} W/m/K ({optical/total*100:.1f}%)")
            print(f"\n{'='*60}")

    def run_all(self):
        print("\n" + "=" * 60)
        print(" 晶格热导率分析程序 (修正版 v2.3)")
        print("=" * 60)
        n = self.scan_materials()
        if n == 0:
            print("错误：未找到任何包含 kappa-mNNN.hdf5 的子目录！")
            return

        print("\n" + "-" * 60)
        print("开始生成分析图表...")
        print("-" * 60)

        tasks = [
            ("热导率温度曲线对比 (100K-1000K)", self.plot_kappa_comparison),
            ("热导率柱状图 (300K)", lambda: self.plot_kappa_bar_chart(300)),
            ("声子物理量分析", self.analyze_phonon_properties),
            ("声子寿命分布热图", self.plot_lifetime_distribution),
            ("振动模式贡献 (按band+频率+累计曲线)", self.analyze_mode_contributions),
            ("模式贡献热图 (band+AO汇总)", self.plot_mode_heatmap),
            ("声学/光学饼状图+柱状图", self.plot_pie_chart),
            ("综合物理量对比", self.plot_combined_comparison),
        ]

        for i, (desc, func) in enumerate(tasks, 1):
            print(f"\n[{i}/{len(tasks)}] {desc}...")
            try:
                func()
            except Exception as e:
                print(f" [警告] {desc} 出错: {e}")
                import traceback
                traceback.print_exc()

        print(f"\n[{len(tasks)+1}/{len(tasks)+1}] 极端材料比较与因素分析...")
        extremes = self.find_extremes()
        self.plot_extreme_comparison(extremes)
        self.analyze_factors(extremes)

        print("\n" + "=" * 60)
        print(f"分析完成！所有结果保存在:\n {self.output_dir}")
        print("=" * 60)


if __name__ == "__main__":
    root = "." if len(sys.argv) < 2 else sys.argv[1]
    out = "analysis_output" if len(sys.argv) < 3 else sys.argv[2]
    analyzer = ThermalConductivityAnalyzer(root_dir=root, output_dir=out,
                                            t_min=100, t_max=1000)
    analyzer.run_all()
