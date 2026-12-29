# Guía de Laboratorio — Protocolo Inmediato y Conexión del Clúster de 4 Nodos WSL2 (Bloque 3)

> [!NOTE]
> Manual operativo paso a paso para el **clúster de 4 PCs idénticos con Windows + WSL2** (`Intel Core i5-14400F`, `10` núcleos físicos / `16` hilos lógicos, `15,54 GiB` RAM, `NVIDIA RTX 3050 8 GB`, **Open MPI `5.0.7` / PRRTE `3.0.8`**). Total del clúster: **`40` núcleos físicos / `64` hilos lógicos + `4× RTX 3050`**.

---

## 1. Protocolo inmediato al llegar al laboratorio ("Ya estoy en el laboratorio")

### Paso 0 — En el Nodo 1 (coordinador, antes incluso de unir los 4 PCs)
Sincroniza la rama `b3-mpi-openmp`, compila en local y certifica los **8 controles** (incluyendo `19/19 [OK]` hasta `xlarge` aprovechando los `15,54 GiB` de RAM del `i5-14400F`) mientras se preparan los otros 3 PCs:

```bash
git fetch --all --prune
git checkout b3-mpi-openmp
git pull --rebase
./check_control.sh --full
```

*(Si aún no existe `b3-mpi-openmp` en local, `git checkout b3-mpi-openmp` la creará rastreando `origin/b3-mpi-openmp`. Debe acabar con `8 OK | 0 FALLOS`).*

### Qué decirle al agente en T3 Code
- Cuando tengas los 4 nodos respondiendo por MPI:
  > *"Estoy en el laboratorio; los 4 nodos ya responden por MPI con `/tmp/hostfile_lab.txt`"*
- Si te atasca algún paso intermedio de red, SSH o `mpirun`, pega la salida exacta del terminal y dime en qué sección de esta guía vas.

---

## 2. Preparar el repositorio, compilación y `data/` en los 4 PCs (`nodo1..nodo4`)

Repite en **cada uno de los 4 PCs**:

1. **Misma ruta absoluta en los 4 nodos:** Lo ideal es que todos tengan el proyecto en la misma ruta (ej. `/home/PPD/hipatia-ppd`). Si algún PC tuviera otro nombre de usuario, crea un enlace simbólico idéntico en los 4 y trabaja siempre desde ahí:
   ```bash
   sudo ln -sfn "$PWD" /opt/hipatia-ppd
   cd /opt/hipatia-ppd
   ```
2. **Datos locales `data/`:** Como `data/` está excluido de Git (los `details.npz` superan `600 MB`), verifica que la carpeta `data/` está copiada en **los 4 PCs** (ej. `ls -lh data/`).
3. **Sincronizar y compilar binario local (`i5-14400F`):**
   ```bash
   git fetch --all --prune && git checkout b3-mpi-openmp && git pull --rebase && ./check_control.sh --quick
   ```
   Esto compila `cpp/build/libhipatia_cpp.so` localmente y valida contrato, literales, `ASAN/UBSAN/LSAN` y auditoría estática OpenMP + MPI en pocos segundos.
4. **Evitar suspensión de WSL2:** Deja **al menos una ventana de terminal WSL2 abierta** en cada uno de los 4 PCs para que Windows no apague la máquina virtual WSL2 por inactividad durante las pruebas.

---

## 3. Red entre los 4 PCs con Windows + WSL2 (Modo `mirrored` y Firewall)

Por defecto, WSL2 usa una red interna NAT (`172.x.x.x`) invisible para los demás ordenadores del aula. Para que los 4 PCs se vean directamente en la LAN (modo `mirrored`, soportado nativamente en el kernel WSL2 `6.18.x` del laboratorio):

> [!IMPORTANT]
> Si el profesorado ya ha dejado configurada la red puenteada / SSH entre los 4 PCs o no dispones de permisos de Administrador en Windows, **consulta al docente la configuración prevista del aula** antes de tocar `.wslconfig` o el firewall.

1. En cada uno de los 4 PCs Windows, crea o edita `%UserProfile%\.wslconfig`:
   ```ini
   [wsl2]
   networkingMode=mirrored
   firewall=true
   ```
2. En PowerShell, reinicia WSL2 y vuelve a abrir la terminal Linux:
   ```powershell
   wsl --shutdown
   ```
   Ya dentro de WSL2, comprueba con `ip -4 addr` que aparece la IP Ethernet real de la LAN del laboratorio (ej. `192.168.x.x` o `10.x.x.x`). Anota la IP de cada PC (`nodo1`..`nodo4`).
3. En **PowerShell como Administrador** en cada uno de los 4 PCs, permite el tráfico TCP entrante dentro de la subred local del aula (`LocalSubnet`) tanto en el firewall de Windows como en el de Hyper-V para WSL2:
   ```powershell
   New-NetFirewallRule -DisplayName "WSL2-Hipatia-MPI-LAN" -Direction Inbound -Action Allow -Protocol TCP -RemoteAddress LocalSubnet
   Set-NetFirewallHyperVVMSetting -Name '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -DefaultInboundAction Allow
   ```

---

## 4. Configurar `openssh-server` (puerto `2222`) y llaves SSH sin contraseña

Usamos el puerto `2222` en WSL2 para no chocar con el posible servicio SSH del propio Windows en el puerto `22`.

### En los 4 PCs (dentro de WSL2)
```bash
sudo apt-get update && sudo apt-get install -y openssh-server
sudo sed -i 's/^#\?Port .*/Port 2222/' /etc/ssh/sshd_config
sudo sed -i 's/^#\?PubkeyAuthentication .*/PubkeyAuthentication yes/' /etc/ssh/sshd_config
sudo service ssh restart
```

### Solo en `nodo1` (coordinador)
1. Genera una llave SSH `ed25519` sin frase de paso:
   ```bash
   ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
   ```
2. Crea `~/.ssh/config` con las IPs LAN reales de los 4 PCs y el mismo usuario WSL:
   ```text
   Host nodo1
       HostName <IP_LAN_NODO1>
       User <usuario_wsl>
       Port 2222
       StrictHostKeyChecking accept-new

   Host nodo2
       HostName <IP_LAN_NODO2>
       User <usuario_wsl>
       Port 2222
       StrictHostKeyChecking accept-new

   Host nodo3
       HostName <IP_LAN_NODO3>
       User <usuario_wsl>
       Port 2222
       StrictHostKeyChecking accept-new

   Host nodo4
       HostName <IP_LAN_NODO4>
       User <usuario_wsl>
       Port 2222
       StrictHostKeyChecking accept-new
   ```
   Ajusta permisos:
   ```bash
   chmod 700 ~/.ssh && chmod 600 ~/.ssh/config
   ```
3. Copia la llave pública a **los 4 nodos, incluido `nodo1`** (te pedirá la contraseña WSL una sola vez por PC):
   ```bash
   for h in nodo1 nodo2 nodo3 nodo4; do ssh-copy-id "$h"; done
   ```

*(OpenMPI respetará automáticamente el `Port 2222` declarado en `~/.ssh/config`; si alguna vez no lo usas, `benchmarks/measure_mpi_b3.py` admite `--ssh-port 2222`).*

---

## 5. Crear `/tmp/hostfile_lab.txt` y escalera de 4 pruebas

Guardamos el `hostfile` en `/tmp/` (fuera del repositorio) para no ensuciar `git status`:

```bash
cat > /tmp/hostfile_lab.txt <<'EOF'
nodo1 slots=1 max_slots=1
nodo2 slots=1 max_slots=1
nodo3 slots=1 max_slots=1
nodo4 slots=1 max_slots=1
EOF
```

> [!TIP]
> `slots=1` combinado con `--map-by ppr:1:node` lanza **exactamente 1 proceso MPI por PC físico**, dejando a OpenMP el control de los **`16` hilos lógicos / `10` núcleos físicos** de cada `i5-14400F` sin sobresuscripción.

### Prueba 1 — SSH sin contraseña en los 4 nodos (~5 s)
```bash
for h in nodo1 nodo2 nodo3 nodo4; do ssh "$h" "hostname && nproc"; done
```
Debe mostrar los 4 nombres de equipo y `16` en cada uno **sin pedir contraseña**.

### Prueba 2 — `mpirun` básico entre los 4 nodos (~5 s)
```bash
timeout 15s mpirun -np 4 --hostfile /tmp/hostfile_lab.txt --map-by ppr:1:node hostname
```
*(Si hay varias interfaces virtuales como Docker o Wi-Fi y se queda esperando, identifica tu interfaz Ethernet/CIDR con `ip -4 addr` y añade `--mca btl_tcp_if_include <eth_o_CIDR> --prtemca oob_tcp_if_include <eth_o_CIDR>`; **no** pases loopback `lo` a `oob_tcp_if_include`).*

### Prueba 3 — Humo Hipatia `19/19` en los 4 nodos (~15 s)
```bash
timeout 60s env OPENBLAS_NUM_THREADS=1 mpirun -np 4 --hostfile /tmp/hostfile_lab.txt --map-by ppr:1:node \
  .venv/bin/python -m practice.run_practice --sky-model anisotropic --problem-size base
```
Debe terminar con **`RESULTADO GLOBAL: CORRECTO`**.

### Prueba 4 — Batería oficial completa del Bloque 3 (con checkpoint `--resume`)
```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python benchmarks/measure_mpi_b3.py \
  --hostfile /tmp/hostfile_lab.txt \
  --ranks 1,2,3,4 \
  --sizes base,medium,large,xlarge \
  --skies isotropic,anisotropic \
  --strategies pipelined,dag_split \
  --warmups 1 --repeats 5 --resume
```
*(Añade `--if-include <eth_o_CIDR>` si la Prueba 2 lo necesitó, y `--ssh-port 2222` solo si no usas `~/.ssh/config`).*

Salidas generadas en `benchmarks/results/`:
- `b3_mpi_raw.csv` y `b3_mpi_results.json`
- `plots/b3_mpi_strong_scaling_boxplots.png`
- `plots/b3_mpi_tproc_vs_tcom_breakdown.png`
- `plots/b3_mpi_gustafson_scaled_efficiency.png`

---

## 6. Solución rápida de problemas típicos en OpenMPI 5 + WSL2

| Síntoma | Causa más habitual | Solución |
| :--- | :--- | :--- |
| `mpirun` se cuelga sin imprimir error | Múltiples interfaces de red (Docker/Wi-Fi/WSL virtual) o firewall bloqueando puertos dinámicos TCP entre nodos | Añadir `--if-include eth0` (o la CIDR LAN real, p. ej. `192.168.1.0/24`) y verificar las reglas de firewall de la Sección 3 en los 4 PCs. |
| `Permission denied` o pide contraseña | Falta `ssh-copy-id nodo1` (sobre el propio coordinador) o permisos incorrectos en `~/.ssh` | Ejecutar `ssh-copy-id nodo1` y `chmod 700 ~/.ssh && chmod 600 ~/.ssh/config ~/.ssh/authorized_keys`. |
| `No such file or directory` en `.venv/bin/python` o `data/` | Ruta absoluta distinta entre PCs o falta copiar `data/` en algún nodo secundario | Unificar ruta (enlace `/opt/hipatia-ppd` en los 4 PCs) y copiar `data/` localmente en todos los nodos. |
| Un nodo deja de responder a mitad de la batería | Windows suspendió la VM WSL2 al cerrar su terminal | Reabrir terminal WSL2 en ese PC, ejecutar `sudo service ssh start` y relanzar la Prueba 4 con `--resume` (salta las configuraciones ya guardadas en `b3_mpi_raw.csv`). |
