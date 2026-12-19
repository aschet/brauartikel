import matplotlib.pyplot as plt
import matplotlib

FONT_SIZE = 12
matplotlib.rcParams.update({
    'font.size': FONT_SIZE,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Fira Sans', 'Arial', 'DejaVu Sans']
})
import numpy as np

T_START = 37
T_EIWEISSR = 50
T_MALTOSE = 65
T_VERZUCKER = 74
T_KOCH = 100
T_ABMAISCH = 78

HR_EIWEISSR = 1.0
HR_MALTOSE_DICK = 1.0
HR_VERZUCKER_DICK = 0.7
HR_KOCH_DICK = 1.0
HR_VERZUCKER_DUN2 = 0.7
HR_KOCH_DUN2 = 1.0

T_EINMAISCHEN = 20
T_PAUSE_DEKO = 10
T_MALTOSE_DICK = 20
T_VERZUCKER_DICK = 10
T_KOCH_DICK = 20
T_VEZUCKER_DUN2 = 10
T_KOCH_DUN2 = 15
T_LAUTER = 20

t_aufheiz_eiweissr = int((T_EIWEISSR - T_START) / HR_EIWEISSR)
t_aufheiz_maltose_dick = int((T_MALTOSE - T_EIWEISSR) / HR_MALTOSE_DICK)
t_aufheiz_verzucker_dick = int((T_VERZUCKER - T_MALTOSE) / HR_VERZUCKER_DICK)
t_aufheiz_koch_dick = int((T_KOCH - T_VERZUCKER) / HR_KOCH_DICK)
t_aufheiz_verzucker_dun2 = int((T_VERZUCKER - T_MALTOSE) / HR_VERZUCKER_DUN2)
t_aufheiz_koch_dun2 = int((T_KOCH - T_VERZUCKER) / HR_KOCH_DUN2)

t_dauer_dick = t_aufheiz_maltose_dick + T_MALTOSE_DICK + t_aufheiz_verzucker_dick + T_VERZUCKER_DICK + t_aufheiz_koch_dick + T_KOCH_DICK

t_dauer_dun2 = t_aufheiz_verzucker_dun2 + T_VEZUCKER_DUN2 + t_aufheiz_koch_dun2 + T_KOCH_DUN2

time_haupt = []
temp_haupt = []

t = 0

time_haupt.extend([t, t+T_EINMAISCHEN])
temp_haupt.extend([T_START, T_START])
t += T_EINMAISCHEN

time_haupt.append(t)
temp_haupt.append(T_EIWEISSR)

time_haupt.extend([t, t+t_dauer_dick])
temp_haupt.extend([T_EIWEISSR, T_EIWEISSR])
t += t_dauer_dick

time_haupt.append(t)
temp_haupt.append(T_MALTOSE)

time_haupt.extend([t, t+T_PAUSE_DEKO])
temp_haupt.extend([T_MALTOSE, T_MALTOSE])
t += T_PAUSE_DEKO

time_haupt.extend([t, t+t_dauer_dun2])
temp_haupt.extend([T_MALTOSE, T_MALTOSE])
t += t_dauer_dun2

time_haupt.append(t)
temp_haupt.append(T_ABMAISCH)

time_haupt.extend([t, t+T_LAUTER])
temp_haupt.extend([T_ABMAISCH, T_ABMAISCH])


time_dick = []
temp_dick = []

t_abz_dick = T_EINMAISCHEN

time_dick.append(t_abz_dick)
temp_dick.append(T_EIWEISSR)

t = t_abz_dick

time_dick.extend([t, t+t_aufheiz_maltose_dick])
temp_dick.extend([T_EIWEISSR, T_MALTOSE])
t += t_aufheiz_maltose_dick

time_dick.extend([t, t+T_MALTOSE_DICK])
temp_dick.extend([T_MALTOSE, T_MALTOSE])
t += T_MALTOSE_DICK

time_dick.extend([t, t+t_aufheiz_verzucker_dick])
temp_dick.extend([T_MALTOSE, T_VERZUCKER])
t += t_aufheiz_verzucker_dick

time_dick.extend([t, t+T_VERZUCKER_DICK])
temp_dick.extend([T_VERZUCKER, T_VERZUCKER])
t += T_VERZUCKER_DICK

time_dick.extend([t, t+t_aufheiz_koch_dick])
temp_dick.extend([T_VERZUCKER, T_KOCH])
t += t_aufheiz_koch_dick

time_dick.extend([t, t+T_KOCH_DICK])
temp_dick.extend([T_KOCH, T_KOCH])
t += T_KOCH_DICK

t_rueck_dick = T_EINMAISCHEN + t_dauer_dick
time_dick.append(t_rueck_dick)
temp_dick.append(T_MALTOSE)


time_dun2 = []
temp_dun2 = []

t_abz_dun2 = T_EINMAISCHEN + t_dauer_dick + T_PAUSE_DEKO

time_dun2.append(t_abz_dun2)
temp_dun2.append(T_MALTOSE)

t = t_abz_dun2

time_dun2.extend([t, t+t_aufheiz_verzucker_dun2])
temp_dun2.extend([T_MALTOSE, T_VERZUCKER])
t += t_aufheiz_verzucker_dun2

time_dun2.extend([t, t+T_VEZUCKER_DUN2])
temp_dun2.extend([T_VERZUCKER, T_VERZUCKER])
t += T_VEZUCKER_DUN2

time_dun2.extend([t, t+t_aufheiz_koch_dun2])
temp_dun2.extend([T_VERZUCKER, T_KOCH])
t += t_aufheiz_koch_dun2

time_dun2.extend([t, t+T_KOCH_DUN2])
temp_dun2.extend([T_KOCH, T_KOCH])
t += T_KOCH_DUN2

t_rueck_dun2 = t_abz_dun2 + t_dauer_dun2
time_dun2.append(t_rueck_dun2)
temp_dun2.append(T_ABMAISCH)


fig, ax = plt.subplots(figsize=(8, 4))
fig.canvas.manager.set_window_title('dekoktion')

# Colorblind-friendly palette: blue, orange, green (Okabe-Ito / Paul Tol variants)
ax.plot(time_haupt, temp_haupt, color='#0072B2', linestyle='-', linewidth=2, label='Hauptmaische', zorder=3)
ax.plot(time_dick, temp_dick, color='#D55E00', linestyle='--', linewidth=2, label='Dickmaische', zorder=2)
ax.plot(time_dun2, temp_dun2, color='#009E73', linestyle='-.', linewidth=2, label='Dünnmaische', zorder=2)

ax.set_xlabel('Zeit (min)', fontsize=FONT_SIZE)
ax.set_ylabel('Temperatur (°C)', fontsize=FONT_SIZE)
ax.tick_params(labelsize=FONT_SIZE)

max_time = max(max(time_haupt), max(time_dun2))
ax.set_xlim(0, max_time)
ax.set_ylim(35, 105)

ax.grid(True, alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

ax.legend(loc='upper left', fontsize=FONT_SIZE, framealpha=0.95)

ax.set_xticks(np.arange(0, int(max_time) + 1, 15))
ax.set_yticks(np.arange(35, 110, 10))

plt.tight_layout()
plt.savefig(
    r'dekoktion.pdf',
    dpi=300,
    bbox_inches='tight'
)

plt.show()
