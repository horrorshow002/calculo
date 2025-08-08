import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
# Feito por Rafael Carrazoni, João Susalla, Cassiano Dall'Osto e Bernardo da Fontoura

def f(x, y):
    return (x**2 + y - 11)**2 + (y**2 + x - 7)**2

def df_dx(x, y):
    return 4*x*(x**2 + y - 11) + 2*(y**2 + x - 7)

def df_dy(x, y):
    return 2*(x**2 + y - 11) + 4*y*(y**2 + x - 7)

def gradient_descent(fx, fy, x0, y0, eta=0.01, n_iter=1000, tol=1e-6):
    xs, ys = [x0], [y0]
    for _ in range(n_iter):
        grad_x = fx(x0, y0)
        grad_y = fy(x0, y0)
        
        if np.sqrt(grad_x**2 + grad_y**2) < tol:
            break
            
        x0 = x0 - eta * grad_x
        y0 = y0 - eta * grad_y
        xs.append(x0)
        ys.append(y0)
    return xs, ys

x0, y0 = 1.30, -2 #Aqui altera os valores de x e y iniciais
eta = 0.01        #Aqui altera o eta
n_iter = 1000     #Aqui o número de iteracoes

path_x, path_y = gradient_descent(df_dx, df_dy, x0, y0, eta, n_iter)


x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)
X, Y = np.meshgrid(x, y)
Z = f(X, Y)

fig = plt.figure(figsize=(12, 5))


ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
ax1.plot(path_x, path_y, [f(x,y) for x,y in zip(path_x, path_y)], color='red', marker='o', markersize=3)
ax1.set_title('Função 3D e caminho do gradiente')
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_zlabel('f(x,y)')


ax2 = fig.add_subplot(122)
contour = ax2.contourf(X, Y, Z, levels=50, cmap='viridis')
ax2.plot(path_x, path_y, 'r-', marker='o', markersize=3)
ax2.set_title('Curva de nível e caminho do gradiente')
ax2.set_xlabel('x')
ax2.set_ylabel('y')
plt.colorbar(contour)

plt.tight_layout()
plt.show()


print(f"Ponto inicial: ({x0}, {y0})")
print(f"Ponto final: ({path_x[-1]:.4f}, {path_y[-1]:.4f})")
print(f"Valor da função no ponto final: {f(path_x[-1], path_y[-1]):.4f}")
print(f"Número de iterações: {len(path_x)-1}")