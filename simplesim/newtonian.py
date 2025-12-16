import matplotlib.pyplot as plt
import numpy as np
import time
g = 9.8
m = 0.1
theta = (45*np.pi)/180
thetadot = 0
R = 0.4
t = 0
dt = 0.01
x = []
y = []

plt.ion()
fig, ax = plt.subplots()

while t < 5:
  x.append(t)
  y.append(theta)
  thetaddot = (-g*np.sin(theta))/R
  thetadot = thetadot + thetaddot * dt
  theta = theta + thetadot * dt
  t = t + dt

  ax.clear()
  ax.plot(x,y)
  ax.set_xlabel('Time (s)')
  ax.set_ylabel('Theta (radians)')
  plt.pause(0.01)


plt.ioff()
plt.show()


