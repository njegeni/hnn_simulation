import matplotlib.pyplot as plt
import numpy as np


g = 9.8
m = 0.1
theta = (45*np.pi)/180
#p = mR^2 * thetad
dt = 0.001
R = 0.4
t = 0
x = []
y = []
x1 = []
y1 = []
y2 = []
y3 = []
y4 = []
p = 0
thetadot = p / (m*R**2)
T = 0.5 * m * R**2 * thetadot**2 #Kinetic
V = (m * g)*(R - R * np.cos(theta))
Etot = T + V

plt.ion()
fig = plt.figure(constrained_layout=True)
axs = fig.subplot_mosaic([['L', 'TR'], ['L', 'BL']],
                         gridspec_kw={'width_ratios':[2, 1]})
                         

while t < 3:
  x.append(theta)
  x1.append(t)
  y.append(p) 
  y1.append(theta)
  y2.append(T)
  y3.append(V)
  y4.append(Etot)
  
  pdot = -m*g*R*np.sin(theta)
  p = p + pdot*dt
  thetadot = p / (m*R**2)
  theta = theta + thetadot*dt
  t = t + dt
  
  #calculating energy?
  T = 0.5 * m * R**2 * thetadot**2 #Kinetic
  V = (m * g)*(R - R * np.cos(theta))
  Etot = T + V
  
  

  #Graphing

#   axs['BL'].clear()
#   axs['BL'].plot(x,y)
#   axs['BL'].set_xlabel('Theta (radians)')
#   axs['BL'].set_ylabel('Momentum (kgms^-1)')
#   axs['BL'].set_title('Momentum vs Theta')
#   plt.pause(0.01)


#   axs['TR'].clear()
#   axs['TR'].plot(x1,y1)
#   axs['TR'].set_title('Theta vs Time')
#   axs['TR'].set_xlabel('Time (s)')
#   axs['TR'].set_ylabel('Theta (radians)')
#   plt.pause(0.01)

#   axs['L'].clear()
#   axs['L'].plot(x1, y2)
#   axs['L'].plot(x1, y3)
#   axs['L'].plot(x1, y4)
#   axs['L'].set_title('Energy')
#   plt.pause(0.01)


# plt.ioff()
# plt.show()


