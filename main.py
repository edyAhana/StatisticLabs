from scipy.stats import multivariate_normal
from scipy.stats import uniform
from scipy.stats import tmean
from scipy.stats import rankdata  
from math import sqrt  
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def normal_destribution_mix(n):
    samples = []
    for i in range(n):
        if(uniform.rvs() < 0.9):
            samples.append(multivariate_normal(mean=[0,0], cov=[[1,0.9],[0.9,1]]).rvs())
        else:  
            samples.append(multivariate_normal(mean=[0,0], cov=[[10,-9],[-9,10]]).rvs())
    return np.array(samples)


sample_sizes = [20,60,100]

repet_numbers = 1000

distributions = {
    "N(0,0,1,1,0)" : lambda n : multivariate_normal(mean=[0,0], cov=[[1,0],[0,1]]).rvs(size=n),
    "N(0,0,1,1,0.5)" : lambda n : multivariate_normal(mean=[0,0], cov=[[1, 0.5],[0.5,1]]).rvs(size=n),
    "N(0,0,1,1,0.9)" : lambda n : multivariate_normal(mean=[0,0], cov=[[1,0.9],[0.9,1]]).rvs(size=n),
    "0.9N(0,0,1,1,0.9) + 0.1N(0,0,10,10,-0.9)" : lambda n : normal_destribution_mix(n)
}

def pirson_coaf(sample):
    n = len(sample)

    x = sample[:,0]
    y = sample[:,1]

    x_mean = tmean(x)
    y_mean = tmean(y)

    dx = x - x_mean
    dy = y - y_mean

    # down = (sum(dx**2) * sum(dy**2)) / n**2
    down = (sum(dx**2) / n) * (sum(dy**2) / n)

    r = (sum(dx*dy) / n) / (sqrt(down))

    return r

def square_coaf(sample):
    x = sample[:,0]
    y = sample[:,1]

    med_x = np.median(x) 
    med_y = np.median(y) 

    n1 = n2 = n3 = n4 = 0
    
    for xi, yi in zip(x, y):
        if xi > med_x and yi > med_y:
            n1 += 1  
        elif xi < med_x and yi > med_y:
            n2 += 1  
        elif xi < med_x and yi < med_y:
            n3 += 1  
        elif xi > med_x and yi < med_y:
            n4 += 1  
    
    n_total = n1 + n2 + n3 + n4

    r_q = ((n1 + n3) - (n2 + n4)) / n_total
    return r_q


def spearman_corr(sample):
    x = sample[:, 0]
    y = sample[:, 1]
    

    u = rankdata(x, method='average')  
    v = rankdata(y, method='average')  
    
    ranks = np.column_stack((u, v))
    return pirson_coaf(ranks) 


def run_calculation():
    print("=" * 80)
    print("РЕЗУЛЬТАТЫ СТАТИСТИЧЕСКОГО АНАЛИЗА")
    print("=" * 80)
    for dist_name, generator in distributions.items():
        print(f"\n{'-' * 80}")
        print(f"Распределение: {dist_name}")
        print(f"{'-' * 80}")
        
        for n in sample_sizes:
            print(f"\nОбъём выборки n = {n}")
            print(f"{'n':<6} {'Коэффициент':<15} {'Среднее':<12} {'Дисперсия':<12}")
            print(f"{'-' * 45}")
            
            pirson_vals = []
            square_vals = []
            spearman_vals = []
            
            for rep in range(repet_numbers):
                sample = generator(n)
                pirson_vals.append(pirson_coaf(sample))
                square_vals.append(square_coaf(sample))
                spearman_vals.append(spearman_corr(sample))
            
            pirson_mean = np.mean(pirson_vals)
            pirson_var = np.var(pirson_vals)
            
            square_mean = np.mean(square_vals)
            square_var = np.var(square_vals)
            
            spearman_mean = np.mean(spearman_vals)
            spearman_var = np.var(spearman_vals)
            
            print(f"{n:<6} {'Пирсон':<15} {pirson_mean:<12.4f} {pirson_var:<12.6f}")
            print(f"{n:<6} {'Квадрантный':<15} {square_mean:<12.4f} {square_var:<12.6f}")
            print(f"{n:<6} {'Спирмен':<15} {spearman_mean:<12.4f} {spearman_var:<12.6f}")


def confidence_ellipse(x, y, ax, n_std=2.58, **kwargs):
    cov = np.cov(x, y)
    mean_x = np.mean(x)
    mean_y = np.mean(y)
    
    eigvals, eigvecs = np.linalg.eig(cov)
    
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    
    width, height = 2 * n_std * np.sqrt(eigvals)
    
    ellipse = Ellipse(xy=(mean_x, mean_y), width=width, height=height,
                      angle=angle, **kwargs)
    ax.add_patch(ellipse)
    return ellipse

def plot_ellipes():
    n_for_plot = 200  
    distributions_for_plot = list(distributions.keys())
    n_samples_for_plot = [20, 60, 100]  
    
    # Для каждого распределения создаем отдельное окно
    for i, dist_name in enumerate(distributions_for_plot):
        # Создаем новое окно для текущего распределения
        fig, axes = plt.subplots(1, len(n_samples_for_plot), 
                                 figsize=(17, 5))
        fig.suptitle(f'Диаграммы рассеяния и эллипсы равновероятности\n{dist_name}', 
                     fontsize=14, y=1.02)
        
        for j, n in enumerate(n_samples_for_plot):
            ax = axes[j]  # Так как теперь axes одномерный
            
            sample = distributions[dist_name](n_for_plot)
            x = sample[:, 0]
            y = sample[:, 1]
            
            ax.scatter(x, y, alpha=0.6, s=20)
            
            confidence_ellipse(x, y, ax, n_std=2.58,
                            edgecolor='red', facecolor='none', linewidth=2)
            
            ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
            ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
            ax.set_title(f'n = {n}')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def main():
    # run_calculation()
    plot_ellipes()

if __name__ == "__main__":
    main()