from lasso.dyna import D3plot,ArrayType,FilterType,Binout
import os
import numpy as np
import pandas as pd

def calculate_MPStrain(strain_xx, strain_yy, strain_zz, strain_xy, strain_yz, strain_xz):
    data = [strain_xx, strain_yy, strain_zz, strain_xy, strain_yz, strain_xz]
    if not all(np.isfinite(v) for v in data):
        return np.nan, np.nan
    matrix = np.zeros((3, 3))
    for i in range(3):
        matrix[i, i] = data[i]
    matrix[0, 1] = data[3]
    matrix[0, 2] = data[5]
    matrix[1, 2] = data[4]
    for i in range(1, 3):
        for j in range(i):
            matrix[i, j] = matrix[j, i]
    eigenvalues, eigenvectors= np.linalg.eig(matrix)
    max_principle_strain = max(eigenvalues)
    min_principle_strain = min(eigenvalues)
    return max_principle_strain,min_principle_strain

def calculate_MPStress(stress_xx, stress_yy, stress_zz, stress_xy, stress_yz, stress_xz):
    data = [stress_xx, stress_yy, stress_zz, stress_xy, stress_yz, stress_xz]
    matrix = np.zeros((3, 3))
    for i in range(3):
        matrix[i, i] = data[i]
    matrix[0, 1] = data[3]
    matrix[0, 2] = data[5]
    matrix[1, 2] = data[4]
    for i in range(1, 3):
        for j in range(i):
            matrix[i, j] = matrix[j, i]
    eigenvalues, eigenvectors= np.linalg.eig(matrix)
    max_principle_stress = max(eigenvalues)
    min_principle_stress = min(eigenvalues)
    return max_principle_stress,min_principle_stress

def MPStrain(d3_path,ids = [89504101, 89504201, 89504301, 89504401, 89504501, 89504601, 89504701, 89504801, 89504901, 89505001, 89505101, 89505201],percent = 0.95):
    n_rib = np.array(ids).shape[0]
    new_path = os.path.dirname(d3_path)
    if os.path.isfile(d3_path):
        save_path1 = os.path.join(new_path,'every_state_RIB_strain.csv')
        save_path2 = os.path.join(new_path, f'every_state_RIB_{percent*100}%strain.csv')

        print(f'正在提取：{d3_path}')

        d3_file = D3plot(d3_path, ArrayType.element_solid_strain)
        element_strains = d3_file.arrays[ArrayType.element_solid_strain]
        principle_strain_history = []
        principle_percent_strain_history = []

        n_frames = element_strains.shape[0]

        for pid in ids:
            mask = d3_file.get_part_filter(FilterType.SOLID,pid)
            element_strain = element_strains[:, mask]
            for i in range(n_frames):
                state_strain = element_strain[i].reshape(-1, 6)
                df_state = pd.DataFrame(state_strain)
                df_state.columns = ['strain_xx', 'strain_yy', 'strain_zz', 'strain_xy', 'strain_yz', 'strain_xz']

                principle_strain_state = []
                for _, row in df_state.iterrows():
                    result,MIN = calculate_MPStrain(**row)
                    principle_strain_state.append(result)
                    principle_strain_state.append(abs(MIN))

                if not principle_strain_state:
                    print(f'  警告: pid={pid}, frame={i+1} 没有匹配到solid单元，已跳过')
                    continue

                principle_strain_state = sorted(principle_strain_state)
                principle_strain_history.append(max(principle_strain_state))

                nelement = np.array(principle_strain_state).shape[0]
                n95 = round(nelement * percent)
                principle_percent_strain_history.append(principle_strain_state[n95-1])

        if not principle_strain_history:
            raise ValueError(f'所有传入的ids均未匹配到任何solid单元: {ids}，请检查d3plot文件中是否存在这些part ID')

        save_data1 = np.array(principle_strain_history, dtype = object)
        save_data1.resize((n_rib, n_frames))
        temp = np.empty((n_rib+1,n_frames),dtype = object)
        for i in range(n_frames):
            temp[0,i] = f'frame{i+1}'
        temp[1:,:] = save_data1
        save_data1 = temp
        np.savetxt(save_path1, save_data1, delimiter=",", fmt='%s')

        save_data2 = np.array(principle_percent_strain_history, dtype=object)
        save_data2.resize((n_rib, n_frames))
        temp = np.empty((n_rib + 1, n_frames), dtype=object)
        for i in range(n_frames):
            temp[0, i] = f'frame{i + 1}'
        temp[1:, :] = save_data2
        save_data2 = temp
        np.savetxt(save_path2, save_data2, delimiter=",", fmt='%s')
        return np.max(temp[1:, :],axis = 1)

def MPStress(d3_path,ids = [89504101, 89504201, 89504301, 89504401, 89504501, 89504601, 89504701, 89504801, 89504901, 89505001, 89505101, 89505201],percent = 0.95):
    n_rib = np.array(ids).shape[0]
    new_path = os.path.dirname(d3_path)
    if os.path.isfile(d3_path):
        save_path1 = os.path.join(new_path,'every_state_RIB_stress.csv')
        save_path2 = os.path.join(new_path, f'every_state_RIB_{percent*100}%stress.csv')

        print(f'正在提取：{d3_path}')

        d3_file = D3plot(d3_path, ArrayType.element_solid_stress)
        element_stresses = d3_file.arrays[ArrayType.element_solid_stress]
        principle_stress_history = []
        principle_percent_stress_history = []

        n_frames = element_stresses.shape[0]

        for pid in ids:
            mask = d3_file.get_part_filter(FilterType.SOLID,pid)
            element_stress = element_stresses[:, mask]
            for i in range(n_frames):
                state_stress = element_stress[i].reshape(-1, 6)
                df_state = pd.DataFrame(state_stress)
                df_state.columns = ['stress_xx', 'stress_yy', 'stress_zz', 'stress_xy', 'stress_yz', 'stress_xz']

                principle_stress_state = []
                for _, row in df_state.iterrows():
                    result,MIN = calculate_MPStress(**row)
                    principle_stress_state.append(result)
                    principle_stress_state.append(abs(MIN))

                if not principle_stress_state:
                    print(f'  警告: pid={pid}, frame={i+1} 没有匹配到solid单元，已跳过')
                    continue

                principle_stress_state = sorted(principle_stress_state)
                principle_stress_history.append(max(principle_stress_state))

                nelement = np.array(principle_stress_state).shape[0]
                n_percent = round(nelement * percent)
                principle_percent_stress_history.append(principle_stress_state[n_percent-1])
        if not principle_stress_history:
            raise ValueError(f'所有传入的ids均未匹配到任何solid单元: {ids}，请检查d3plot文件中是否存在这些part ID')

        #保存数据
        save_data1 = np.array(principle_stress_history, dtype = object)
        save_data1.resize((n_rib, n_frames))
        temp = np.empty((n_rib+1,n_frames),dtype = object)
        for i in range(n_frames):
            temp[0,i] = f'frame{i+1}'
        temp[1:,:] = save_data1
        save_data1 = temp
        np.savetxt(save_path1, save_data1, delimiter=",", fmt='%s')

        save_data2 = np.array(principle_percent_stress_history, dtype=object)
        save_data2.resize((n_rib, n_frames))
        temp = np.empty((n_rib + 1, n_frames), dtype=object)
        for i in range(n_frames):
            temp[0, i] = f'frame{i + 1}'
        temp[1:, :] = save_data2
        save_data2 = temp
        np.savetxt(save_path2, save_data2, delimiter=",", fmt='%s')
        #
        print()
        return np.max(temp[1:, :],axis = 1)