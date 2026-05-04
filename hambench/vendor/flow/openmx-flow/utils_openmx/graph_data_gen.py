'''
Descripttion: The scripts used to generate the input file graph_data.npz for HamGNN.
version: 0.1
Author: Yang Zhong
Date: 2022-11-24 19:07:54
LastEditors: Yang Zhong
LastEditTime: 2023-12-18 16:13:22
'''

import json
import numpy as np
import os
import subprocess
import sys
import tempfile
from torch_geometric.data import Data
import torch
from pymatgen.core.periodic_table import Element
import argparse
import logging
from pathlib import Path
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from graph_defs import (
    au2ang,
    basis_def_14,
    basis_def_19,
    basis_def_26,
    pattern_coor,
    pattern_eng,
    pattern_latt,
    pattern_md,
)

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
parent_dir = current_dir.parent
max_SCF_skip = 200

def _default_read_openmx_path() -> str:
    read_openmx_path = parent_dir.parent / "binr" / "read_openmx"
    if not read_openmx_path.exists():
        read_openmx_path = parent_dir.parent / "bin" / "read_openmx"
    return str(read_openmx_path.resolve())


def _strip_optional_hs_blocks(text: str, *, keys: tuple[str, ...] = ("Mon", "Moff")) -> str:
    filtered: list[str] = []
    prefixes = tuple(f'"{key}":' for key in keys)
    for line in text.splitlines():
        if line.startswith(prefixes):
            continue
        filtered.append(line)
    return "\n".join(filtered)


def _load_hs_json(path: str | Path) -> dict:
    hs_path = Path(path)
    text = hs_path.read_text(encoding="utf-8", errors="ignore")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        sanitized = _strip_optional_hs_blocks(text)
        if sanitized == text:
            raise ValueError(f"{hs_path} cannot be decoded as JSON") from exc
        logging.warning(
            "failed to decode %s; retrying after dropping optional Mon/Moff blocks",
            hs_path,
        )
        try:
            payload = json.loads(sanitized)
        except json.JSONDecodeError as retry_exc:
            raise ValueError(f"{hs_path} cannot be decoded as JSON, even after dropping Mon/Moff") from retry_exc
    if not isinstance(payload, dict):
        raise ValueError(f"{hs_path} did not decode to a mapping")
    return payload


def _read_openmx_hs_json(*, scf_path: str | Path, scfout_path: str | Path, read_openmx_path: str) -> dict:
    scfout = Path(scfout_path).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="hambench_read_openmx_") as tmpdir:
        tmpdir_path = Path(tmpdir).resolve()
        hs_path = tmpdir_path / "HS.json"
        proc = subprocess.run(
            [str(read_openmx_path), str(scfout)],
            cwd=str(tmpdir_path),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise ValueError(
                f"{scfout} read_openmx failed with exit code {proc.returncode}.\n"
                f"stdout:\n{proc.stdout[-2000:]}\n"
                f"stderr:\n{proc.stderr[-2000:]}"
            )
        if not hs_path.exists():
            raise ValueError(f"{scfout} Hs is not found!")
        return _load_hs_json(hs_path)


def _require_same_hs_topology(reference: dict, candidate: dict, *, reference_name: str, candidate_name: str) -> None:
    for key in ("edge_index", "inv_edge_idx", "cell_shift"):
        ref_value = np.asarray(reference.get(key))
        cand_value = np.asarray(candidate.get(key))
        if ref_value.shape != cand_value.shape or not np.array_equal(ref_value, cand_value):
            raise ValueError(
                f"{candidate_name} topology does not match {reference_name}: "
                f"{key} differs ({cand_value.shape} vs {ref_value.shape})"
            )

    for key in ("pos", "nbr_shift"):
        ref_value = np.asarray(reference.get(key), dtype=float)
        cand_value = np.asarray(candidate.get(key), dtype=float)
        if ref_value.shape != cand_value.shape or not np.allclose(ref_value, cand_value, rtol=1.0e-7, atol=1.0e-7):
            raise ValueError(
                f"{candidate_name} topology does not match {reference_name}: "
                f"{key} differs ({cand_value.shape} vs {ref_value.shape})"
            )


def graph_data_gen(input):
    read_openmx_path = input.get("read_openmx_path") or _default_read_openmx_path()
    read_openmx_path = str(Path(read_openmx_path).expanduser().resolve())
    logging.debug(f"read_openmx_path: {read_openmx_path}")
    nao_max = input['nao_max']
    graph_data_path = input['graph_data_save_path']
    # scfout_paths = input['scfout_paths'] # The directory of the .scfout file calculated by openmx/openmx_postprocess, or a wildcard directory name to match multiple directories
    scf_path = input["scf_path"]
    system_name= input['system_name'] # The system name, used to get scf results if scf applied
    isscf = input.get('ifscf', False) 
    dat_file_name = input['dat_file_name']
    r_mat = input.get('r_mat', True)
    if isscf:
        std_file_name =system_name+".std" # None if no openmx computation is performed
        scfout_file_name = system_name+".scfout" # If the openmx self-consistent Hamiltonian is not required as the target, "overlap.scfout" can be used instead.
    else:
        std_file_name = None
        scfout_file_name="overlap.scfout"
    soc_switch = input['soc_switch'] # generate graph_data.npz for SOC (True) or Non-SOC (False) Hamiltonian
    if 'doping_charge' in input:
        doping_charge = input['doping_charge']
    else:
        doping_charge = 0.0
    ################################ Input parameters end ####################

    if nao_max == 14:
        basis_def = basis_def_14
    elif nao_max == 19:
        basis_def = basis_def_19
    elif nao_max == 26:
        basis_def = basis_def_26
    else:
        raise NotImplementedError
    
    graphs = dict()
    # if not os.path.exists(graph_data_path):
    #     os.makedirs(graph_data_path)
    # scfout_paths = glob.glob(scfout_paths)
    # scfout_paths = natsort.natsorted(scfout_paths)
    logging.debug(f"Processing {scf_path} ...")
    # file paths
    f_sc = os.path.join(scf_path, scfout_file_name)
    f_dat = os.path.join(scf_path, dat_file_name)
    f_H0 = os.path.join(scf_path, "overlap.scfout")

    logging.debug(f"\ndat path: {f_dat}")
    logging.debug(f"\nH0path: {f_H0}")
    logging.debug(f"Scfpath: {f_sc}")

    logging.debug(f"std path: {std_file_name}")
    # read energy
    if std_file_name is not None: 
        logging.debug(f"triggered to read std file: {std_file_name}")  
        f_std = os.path.join(scf_path, std_file_name) 
        if os.path.exists(f_std):
            try:
                with open(f_std, 'r') as f:
                    content = f.read()
                    Enpy = float(pattern_eng.findall((content).strip())[0][-1])
                    max_SCF = int(pattern_md.findall((content).strip())[-1][-1])
            except:
                raise(ValueError(f"Failed to read energy from {f_std}. "))
        else:
            logging.debug(f"std file missing; continue without energy metadata: {f_std}")
            Enpy = 0.0
            max_SCF = 1
    else:
        Enpy = 0.0
        max_SCF = 1    
    # # check if the calculation is converged
    # logging.debug(f"Energy: {Enpy}, max_SCF: {max_SCF}")
    # if max_SCF > max_SCF_skip:
    #     continue  
    # Read crystal parameters
    try:
        with open(f_dat,'r') as f:
            content = f.read()
            speciesAndCoordinates = pattern_coor.findall((content).strip())
            latt = pattern_latt.findall((content).strip())[0]
            latt = np.array([float(var) for var in latt]).reshape(-1, 3)/au2ang
    
            species = []
            coordinates = []
            for item in speciesAndCoordinates:
                species.append(item[0])
                coordinates += item[1:]
            z = atomic_numbers = np.array([Element[s].Z for s in species])
            coordinates = np.array([float(pos) for pos in coordinates]).reshape(-1, 3)/au2ang
    except:
        raise(ValueError(f"Failed to read crystal parameters from {f_dat}. "))
    
    if soc_switch:
        # read hopping parameters
        #TODO:对soc分支增加r_mat的处理
        try:
            scf_load_dict = _read_openmx_hs_json(
                scf_path=scf_path,
                scfout_path=f_sc,
                read_openmx_path=read_openmx_path,
            )
        except Exception as exc:
            raise(ValueError(f'{f_sc} Hs is not read successfully!')) from exc
        pos = np.array(scf_load_dict['pos'])
        edge_index = np.array(scf_load_dict['edge_index'])
        inv_edge_idx = np.array(scf_load_dict['inv_edge_idx'])
        #
        Hon = scf_load_dict['Hon']
        Hoff = scf_load_dict['Hoff']
        iHon = scf_load_dict['iHon']
        iHoff = scf_load_dict['iHoff']
        nbr_shift = np.array(scf_load_dict['nbr_shift'])
        cell_shift = np.array(scf_load_dict['cell_shift'])

        if len(inv_edge_idx) != len(edge_index[0]):
            print('Wrong info: len(inv_edge_idx) != len(edge_index[0]) !')
            quit()

        # Initialize Hks and iHks 
        num_sub_matrix = pos.shape[0] + edge_index.shape[1]
        Hks = np.zeros((num_sub_matrix, 4, nao_max**2))   
        iHks = np.zeros((num_sub_matrix, 3, nao_max**2))
        S = np.zeros((num_sub_matrix, nao_max**2))

        # on-site
        for iatm in range(len(z)):
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src = z[iatm]
            mask[basis_def[src][:,None], basis_def[src][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            for i in range(4):
                Hks[iatm, i][mask] = np.array(Hon[i][iatm]) 
            for i in range(3):
                iHks[iatm, i][mask] = np.array(iHon[i][iatm])    

        # off-site
        for iedge in range(len(edge_index[0])):
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src, tar = z[edge_index[0, iedge]], z[edge_index[1, iedge]]
            mask[basis_def[src][:,None], basis_def[tar][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            for i in range(4):
                Hks[iedge + len(z), i][mask] = np.array(Hoff[i][iedge]) 
            for i in range(3):
                iHks[iedge + len(z), i][mask] = np.array(iHoff[i][iedge])
        #
        hamiltonian_real = np.zeros((num_sub_matrix, 2*nao_max, 2*nao_max)) 
        hamiltonian_real[:,:nao_max,:nao_max] = Hks[:,0,:].reshape(-1, nao_max, nao_max)
        hamiltonian_real[:,:nao_max, nao_max:] = Hks[:,2,:].reshape(-1,nao_max, nao_max)
        hamiltonian_real[:,nao_max:,:nao_max] = Hks[:,2,:].reshape(-1,nao_max, nao_max)
        hamiltonian_real[:,nao_max:,nao_max:] = Hks[:,1,:].reshape(-1,nao_max, nao_max)
        hamiltonian_real = hamiltonian_real.reshape(-1, (2*nao_max)**2)

        hamiltonian_imag = np.zeros((num_sub_matrix, 2*nao_max, 2*nao_max)) 
        hamiltonian_imag[:,:nao_max,:nao_max] = iHks[:,0,:].reshape(-1, nao_max, nao_max)
        hamiltonian_imag[:,:nao_max, nao_max:] = (Hks[:,3,:] + iHks[:,2,:]).reshape(-1, nao_max, nao_max)
        hamiltonian_imag[:,nao_max:,:nao_max] = -(Hks[:,3,:] + iHks[:,2,:]).reshape(-1, nao_max, nao_max)
        hamiltonian_imag[:,nao_max:,nao_max:] = iHks[:,1,:].reshape(-1, nao_max, nao_max)
        hamiltonian_imag = hamiltonian_imag.reshape(-1, (2*nao_max)**2)

        # read H0
        try:
            h0_load_dict = _read_openmx_hs_json(
                scf_path=scf_path,
                scfout_path=f_H0,
                read_openmx_path=read_openmx_path,
            )
            logging.debug(f'{f_H0} is read successfully!')
        except Exception as exc:
            raise(ValueError(f'{f_H0} is not read successfully!')) from exc
        _require_same_hs_topology(
            scf_load_dict,
            h0_load_dict,
            reference_name=f_sc,
            candidate_name=f_H0,
        )
        #
        Son = h0_load_dict['Son']
        Soff = h0_load_dict['Soff']
        Hon0 = h0_load_dict['Hon']
        Hoff0 = h0_load_dict['Hoff']
        iHon0 = h0_load_dict['iHon']
        iHoff0 = h0_load_dict['iHoff']
        Lon = h0_load_dict['Lon']
        Loff = h0_load_dict['Loff']

        # initialize Hks0 and iHks0
        num_sub_matrix = pos.shape[0] + edge_index.shape[1]
        Hks0 = np.zeros((num_sub_matrix, 4, nao_max**2))   
        iHks0 = np.zeros((num_sub_matrix, 3, nao_max**2))
        L = np.zeros((num_sub_matrix, nao_max**2, 3))

        # on-site
        for iatm in range(len(z)):
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src = z[iatm]
            mask[basis_def[src][:,None], basis_def[src][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            L[iatm][mask] = np.array(Lon[iatm])
            for i in range(4):
                Hks0[iatm, i][mask] = np.array(Hon0[i][iatm]) 
            for i in range(3):
                iHks0[iatm, i][mask] = np.array(iHon0[i][iatm])

            # off-site
            for iedge in range(len(edge_index[0])):
                mask = np.zeros((nao_max, nao_max), dtype=int)
                src, tar = z[edge_index[0, iedge]], z[edge_index[1, iedge]]
                mask[basis_def[src][:,None], basis_def[tar][None,:]] = 1
                mask = (mask > 0).reshape(-1)
                L[len(z)+iedge][mask] = np.array(Loff[iedge])
                for i in range(4):
                    Hks0[iedge + len(z), i][mask] = np.array(Hoff0[i][iedge]) 
                for i in range(3):
                    iHks0[iedge + len(z), i][mask] = np.array(iHoff0[i][iedge])

            hamiltonian_real0 = np.zeros((num_sub_matrix, 2*nao_max, 2*nao_max)) 
            hamiltonian_real0[:,:nao_max,:nao_max] = Hks0[:,0,:].reshape(-1, nao_max, nao_max)
            hamiltonian_real0[:,:nao_max, nao_max:] = Hks0[:,2,:].reshape(-1,nao_max, nao_max)
            hamiltonian_real0[:,nao_max:,:nao_max] = Hks0[:,2,:].reshape(-1,nao_max, nao_max)
            hamiltonian_real0[:,nao_max:,nao_max:] = Hks0[:,1,:].reshape(-1,nao_max, nao_max)
            hamiltonian_real0 = hamiltonian_real0.reshape(-1, (2*nao_max)**2)

            hamiltonian_imag0 = np.zeros((num_sub_matrix, 2*nao_max, 2*nao_max)) 
            hamiltonian_imag0[:,:nao_max,:nao_max] = iHks0[:,0,:].reshape(-1, nao_max, nao_max)
            hamiltonian_imag0[:,:nao_max, nao_max:] = (Hks0[:,3,:] + iHks0[:,2,:]).reshape(-1, nao_max, nao_max)
            hamiltonian_imag0[:,nao_max:,:nao_max] = -(Hks0[:,3,:] + iHks0[:,2,:]).reshape(-1, nao_max, nao_max)
            hamiltonian_imag0[:,nao_max:,nao_max:] = iHks0[:,1,:].reshape(-1, nao_max, nao_max)
            hamiltonian_imag0 = hamiltonian_imag0.reshape(-1, (2*nao_max)**2)

        for iatm in range(len(z)):
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src = z[iatm]
            mask[basis_def[src][:,None], basis_def[src][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            S[iatm][mask] = np.array(Son[iatm])

        for iedge in range(len(edge_index[0])):
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src, tar = z[edge_index[0, iedge]], z[edge_index[1, iedge]]
            mask[basis_def[src][:,None], basis_def[tar][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            S[len(z)+iedge][mask] = np.array(Soff[iedge])

        graphs[0] = Data( z=torch.LongTensor(z),
                            cell = torch.Tensor(latt[None,:,:]),
                            total_energy=Enpy,
                            pos=torch.FloatTensor(pos),
                            node_counts=torch.LongTensor([len(z)]),
                            edge_index=torch.LongTensor(edge_index),
                            inv_edge_idx=torch.LongTensor(inv_edge_idx),
                            nbr_shift=torch.FloatTensor(nbr_shift),
                            cell_shift=torch.LongTensor(cell_shift),
                            Hon=torch.FloatTensor(hamiltonian_real[:len(z),:]),
                            Hoff=torch.FloatTensor(hamiltonian_real[len(z):,:]),
                            iHon=torch.FloatTensor(hamiltonian_imag[:len(z),:]),
                            iHoff=torch.FloatTensor(hamiltonian_imag[len(z):,:]),
                            Hon0=torch.FloatTensor(hamiltonian_real0[:len(z),:]),
                            Hoff0=torch.FloatTensor(hamiltonian_real0[len(z):,:]),
                            iHon0=torch.FloatTensor(hamiltonian_imag0[:len(z),:]),
                            iHoff0=torch.FloatTensor(hamiltonian_imag0[len(z):,:]),
                            overlap=torch.FloatTensor(S),
                            Son = torch.FloatTensor(S[:pos.shape[0],:]),
                            Soff = torch.FloatTensor(S[pos.shape[0]:,:]),
                            Lon = torch.FloatTensor(L[:pos.shape[0],:,:]),
                            Loff = torch.FloatTensor(L[pos.shape[0]:,:,:]),
                            doping_charge = torch.FloatTensor([doping_charge]))
    else:
        # read hopping parameters
        logging.debug(os.path.exists(f_sc))
        try:
            scf_load_dict = _read_openmx_hs_json(
                scf_path=scf_path,
                scfout_path=f_sc,
                read_openmx_path=read_openmx_path,
            )
        except Exception as exc:
            raise(ValueError(f'{f_sc} Hs is not read successfully!')) from exc

        pos = np.array(scf_load_dict['pos'])
        edge_index = np.array(scf_load_dict['edge_index'])
        inv_edge_idx = np.array(scf_load_dict['inv_edge_idx'])
        Hon = scf_load_dict['Hon'][0]
        Hoff = scf_load_dict['Hoff'][0]
        nbr_shift = np.array(scf_load_dict['nbr_shift'])
        cell_shift = np.array(scf_load_dict['cell_shift'])

        if len(inv_edge_idx) != len(edge_index[0]):
            print('Wrong info: len(inv_edge_idx) != len(edge_index[0]) !')
            sys.exit()

        num_sub_matrix = pos.shape[0] + edge_index.shape[1]
        H = np.zeros((num_sub_matrix, nao_max**2))
        S = np.zeros((num_sub_matrix, nao_max**2))

        for i, sub_maxtrix_H in enumerate(Hon):
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src = z[i]
            mask[basis_def[src][:,None], basis_def[src][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            H[i][mask] = np.array(sub_maxtrix_H)

        num = 0
        for sub_maxtrix_H in Hoff:
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src, tar = z[edge_index[0, num]], z[edge_index[1, num]]
            mask[basis_def[src][:,None], basis_def[tar][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            H[num + len(z)][mask] = np.array(sub_maxtrix_H)
            num = num + 1

        # read H0
        try:
            h0_load_dict = _read_openmx_hs_json(
                scf_path=scf_path,
                scfout_path=f_H0,
                read_openmx_path=read_openmx_path,
            )
        except Exception as exc:
            raise(ValueError(f'{f_H0} is not read successfully!')) from exc
        _require_same_hs_topology(
            scf_load_dict,
            h0_load_dict,
            reference_name=f_sc,
            candidate_name=f_H0,
        )

        Son = h0_load_dict['Son']
        Soff = h0_load_dict['Soff']
        Hon0 = h0_load_dict['Hon'][0]
        Hoff0 = h0_load_dict['Hoff'][0]

        num_sub_matrix = pos.shape[0] + edge_index.shape[1]
        H0 = np.zeros((num_sub_matrix, nao_max**2))

        for i, sub_maxtrix_H in enumerate(Hon0):
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src = z[i]
            mask[basis_def[src][:,None], basis_def[src][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            H0[i][mask] = np.array(sub_maxtrix_H)

        num = 0
        for sub_maxtrix_H in Hoff0:
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src, tar = z[edge_index[0, num]], z[edge_index[1, num]]
            mask[basis_def[src][:,None], basis_def[tar][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            H0[num + len(z)][mask] = np.array(sub_maxtrix_H)
            num = num + 1

        for i, sub_maxtrix_S in enumerate(Son):
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src = z[i]
            mask[basis_def[src][:,None], basis_def[src][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            S[i][mask] = np.array(sub_maxtrix_S)

        num = 0
        for sub_maxtrix_S in Soff:
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src, tar = z[edge_index[0, num]], z[edge_index[1, num]]
            mask[basis_def[src][:,None], basis_def[tar][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            S[num + len(z)][mask] = np.array(sub_maxtrix_S)
            num = num + 1

        if r_mat:
            if 'Pon' not in h0_load_dict or 'Poff' not in h0_load_dict:
                raise ValueError("r_mat is True, but 'Pon' or 'Poff' not found in HS.json!")
            Ron = h0_load_dict['Pon']
            Roff = h0_load_dict['Poff']
            R = np.zeros((3, num_sub_matrix, nao_max**2))

            for i, sub_maxtrix_H in enumerate(Hon):
                mask = np.zeros((nao_max, nao_max), dtype=int)
                src = z[i]
                mask[basis_def[src][:,None], basis_def[src][None,:]] = 1
                mask = (mask > 0).reshape(-1)
                ron_i = np.array(Ron[i])
                R[0, i, mask] = ron_i[:, 0]
                R[1, i, mask] = ron_i[:, 1]
                R[2, i, mask] = ron_i[:, 2]

            num = 0
            for sub_maxtrix_H in Hoff:
                mask = np.zeros((nao_max, nao_max), dtype=int)
                src, tar = z[edge_index[0, num]], z[edge_index[1, num]]
                mask[basis_def[src][:,None], basis_def[tar][None,:]] = 1
                mask = (mask > 0).reshape(-1)
                roff_i = np.array(Roff[num])
                R[0, num + len(z), mask] = roff_i[:, 0]
                R[1, num + len(z), mask] = roff_i[:, 1]
                R[2, num + len(z), mask] = roff_i[:, 2]
                num = num + 1

            for iatm in range(len(z)):
                center_atom_pos = pos[iatm]
                S_on_block = S[iatm, :]
                R[0, iatm, :] += center_atom_pos[0] * S_on_block
                R[1, iatm, :] += center_atom_pos[1] * S_on_block
                R[2, iatm, :] += center_atom_pos[2] * S_on_block

            for iedge in range(edge_index.shape[1]):
                src_atom = edge_index[0, iedge]
                center_atom_pos = pos[src_atom]
                matrix_idx = len(z) + iedge
                S_off_block = S[matrix_idx, :]
                R[0, matrix_idx, :] += center_atom_pos[0] * S_off_block
                R[1, matrix_idx, :] += center_atom_pos[1] * S_off_block
                R[2, matrix_idx, :] += center_atom_pos[2] * S_off_block
        else:
            R = None

        # R_fake = torch.FloatTensor(S.unsqueeze(0).repeat(3, 1, 1))


 
        # save in Data
        graphs[0] = Data(z=torch.LongTensor(z),
                            cell = torch.Tensor(latt[None,:,:]),
                            total_energy=Enpy,
                            pos=torch.FloatTensor(pos),
                            node_counts=torch.LongTensor([len(z)]),
                            edge_index=torch.LongTensor(edge_index),
                            inv_edge_idx=torch.LongTensor(inv_edge_idx),
                            nbr_shift=torch.FloatTensor(nbr_shift),
                            cell_shift=torch.LongTensor(cell_shift),
                            hamiltonian=torch.FloatTensor(H),
                            overlap=torch.FloatTensor(S),
                            Hon = torch.FloatTensor(H[:pos.shape[0],:]),
                            Hoff = torch.FloatTensor(H[pos.shape[0]:,:]),
                            Hon0 = torch.FloatTensor(H0[:pos.shape[0],:]),
                            Hoff0 = torch.FloatTensor(H0[pos.shape[0]:,:]),
                            Son = torch.FloatTensor(S[:pos.shape[0],:]),
                            Soff = torch.FloatTensor(S[pos.shape[0]:,:]),
                            doping_charge = torch.FloatTensor([doping_charge]),
                            R= torch.FloatTensor(R) if r_mat else None)
    if len(graphs) == 0:
        print('No valid data found! Please check the input paths or if the DFT calculations are converged.')
    else:
        graph = graphs[0]
        graph_items = (
            graph.to_dict().items()
            if hasattr(graph, "to_dict")
            else ((key, getattr(graph, key)) for key in graph.keys())
        )
        np.savez(
            graph_data_path,
            **{
                str(key): (
                    value.detach().cpu().numpy()
                    if hasattr(value, "detach")
                    else (value.cpu().numpy() if hasattr(value, "cpu") and hasattr(value, "numpy") else value)
                )
                for key, value in graph_items
                if value is not None
            }
        )
        print('The graph data is saved in %s' % graph_data_path)
if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="Generate graph data for HamGNN.")
    argparser.add_argument('--graph_data_save_path', type=str, required=True, help='Path to save the graph data.')
    argparser.add_argument('--scf_path', type=str, required=True, help='Path to the directory containing the .scfout file calculated by OpenMX/OpenMX_postprocess.')
    argparser.add_argument('--dat_file_name', type=str, required=True, help='Name of the .dat file generated by OpenMX.')
    argparser.add_argument('--nao_max', type=int, default=26, choices=[14, 19, 26], help='Maximum number of atomic orbitals (NAO) to consider. Default is 26.')
    argparser.add_argument('--soc_switch', type=lambda x: (str(x).lower() == 'true'), default=False, help='Whether to generate graph data for SOC (True) or Non-SOC (False) Hamiltonian. Default is False.')
    argparser.add_argument('--doping_charge', type=float, default=0.0, help='Doping charge to be added to the system. Default is 0.0.')
    argparser.add_argument('--system_name', type=str, help='The system name, used to get scf results if scf applied.')
    argparser.add_argument('--ifscf', type=lambda x: (str(x).lower() == 'true'), default=False, help='Whether to use self-consistent Hamiltonian from OpenMX. Default is False.')
    argparser.add_argument('--read_openmx_path', type=str, default=None, help='Path to the read_openmx binary.')
    args = argparser.parse_args()
    input = {
        'graph_data_save_path': args.graph_data_save_path,
        'scf_path': args.scf_path,
        'dat_file_name': args.dat_file_name,
        'nao_max': args.nao_max,
        'soc_switch': args.soc_switch,
        'doping_charge': args.doping_charge,
        'system_name': args.system_name,
        'ifscf': args.ifscf,
        'read_openmx_path': args.read_openmx_path,
    }
    logging.debug(f"Input parameters: {input}")
    graph_data_gen(input)

