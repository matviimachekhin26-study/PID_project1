## Налаштування пари (консоль адміністратора)    інструкцію зроблено з допомогою ШІ

```powershell
# 1. Консоль адміністратора (setupc змінює драйвер)
Start-Process powershell -Verb RunAs

# 2. У новому вікні: перейти в теку com0com (setupc шукає там свої файли)
cd "C:\Program Files (x86)\com0com"

# 3. Подивитися наявні пари
.\setupc list

# 4. Нова пара, лише якщо потрібна
.\setupc install - -                           # назви CNCAn/CNCBn
.\setupc install PortName=COM5 PortName=COM6   # або одразу COM5/COM6

# 5. Щоб програма не зависала на записі, коли двигун ще не запущено
.\setupc change CNCA0 EmuOverrun=yes
.\setupc change CNCB0 EmuOverrun=yes

# Видалити пару номер 0, якщо треба
.\setupc remove 0
```

## Запуск (звичайні консолі, тека проєкту)

```powershell
python com_motor.py --list   # перевірка: Python бачить пару
python com_motor.py          # консоль 1: двигун займає кінець «B» (CNCB0)
python PID3.py               # консоль 2: «Реальний об'єкт» → «Знайти двигун» або одразу «Пуск»
```
