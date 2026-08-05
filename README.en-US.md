

# School of Information Science Cluster Usage Tutorial: External Environments
lzp59@mail.ustc.edu.cn  
2024.10.30

### Changelog
- Updated the [Disk Usage Statistics](#统计所有文件文件夹大小-包含隐藏的文件) command
- Added more content to [Create Conda Environment](#213-创建-conda-环境)
- Added practical commands for [pip mirror switching](#pip换源)
- Added [relevant reminders](#️注意) for Miniconda installation
- Added content related to [PBS File Writing](#22-编写-pbs-文件提交-job)
- Added an [interactive code debugging example](#以交互式方式进入容器进行代码调试示例相当于使用-startdcker-命令后手动操作-script_file_path-里的内容)

## 0. Prerequisites for This Tutorial
1. Cluster [User Manual](https://git.ustc.edu.cn/ypb/gpu-cluster)
2. Conda [Usage Guide](https://zhuanlan.zhihu.com/p/483716942)
3. Docker [Basics](https://www.runoob.com/docker/docker-tutorial.html)

## 1. Why Use External Environments
The cluster uses the PBS scheduling system to manage jobs. Jobs run inside containers, which are associated with images, and running jobs on the cluster requires using self-made images.

If you follow the image creation method in the [User Manual](#0-使用本教程需要的前置学习内容), you may encounter many issues, such as cumbersome compilation, quantity limits, and the inability to modify after submission. If you need to install other packages, upgrade package versions, or compile from source, you would need to rebuild the image. Using an external environment avoids these problems.

Simply put, a base image is a minimal system with only the files required to boot. The image created according to the [User Manual](#0-使用本教程需要的前置学习内容) installs the software environment needed to run the code within the system. Mounting user directories like ghome and gdata is equivalent to connecting an external hard drive to the system. An external environment is equivalent to installing the required software environment on that external hard drive. This allows you to modify the software environment without changing the image.

## 2. Using External Environments
### 2.0. Preparation
1. [Apply for a cluster account](https://data-science.ustc.edu.cn/_upload/article/files/49/eb/a587f35745a6b61c69f0da271e8e/aefd6cfe-ecbf-404d-8994-fd133e7bf074.pdf)
2. Log in to the cluster. Recommended tools: VS Code, Xshell, WinSCP, iTerm2, FileZilla, etc.  

After logging in, navigate to the gwork node and the ghome/username directory:
```shell
[liuzp@gwork ~]$
```
3. Install and configure [Miniconda](https://docs.anaconda.com/miniconda/#quick-command-line-install) (⬅️ If wget is slow, click here to download manually)  

Below are the installation commands provided by the official Miniconda website:
```shell
# installing
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh

# After installing, close and reopen your terminal application or refresh it by running the following command:
source ~/miniconda3/bin/activate

# To initialize conda on all available shells, run the following command:
conda init --all
```
After completion, you can use the `conda` command, for example:
```shell
(base)[liuzp@gwork ~]$ conda env list
# conda environments:
#
base                  *  /ghome/liuzp/miniconda3
```
##### ⚠️ Note:  
The installation commands above will install Miniconda3 into the ghome directory. However, the ghome directory has a 50GB limit. Therefore, it is recommended to install Miniconda3 directly into the gdata directory. Note that you will need to use the actual installation directory of Miniconda in the subsequent Dockerfile. Alternatively, you can create a symbolic link in ghome pointing to gdata/username/miniconda3, allowing you to use /ghome/username/miniconda3 directly in the Dockerfile.  

If Miniconda3 is already installed in the ghome directory, you can [refer to this section](#ghome-容量不够), but be aware that extracting/decompressing will be very slow.
### 2.1. Determine the versions of required software packages (CUDA, PyTorch, Python, etc.), and create the image and conda environment
#### 2.1.1. Determine Software Package Versions
It is recommended to first consider the CUDA version, as different nodes in the cluster support different CUDA versions.  
Log in to the cluster via SSH, and run `chk_gpu` on the gwork node to view all jobs and node information in the cluster. `[x]` indicates that a GPU is occupied:
```shell
(base)[liuzp@gwork ~]$ chk_gpu
Jobid	User	   JobName       		Req_parm    Queue_time	    S Run_time   Alloc_GPUS

108305	tangcb     ..former_oldlong30	1:gpus=8:f  20241004 02:04:08 R 323:40:19  G145-gpu/7/6/5/4/3/2/1/0
...
...
...
113054	wangzx     rmv               	1:gpus=8:E  20241030 12:01:09 R 01:37:13   G114-gpu/7/6/5/4/3/2/1/0

GPU used detail:
--1080Ti--  Valid type: 1:S  2:D  4:Q  8:E  ----
         0  1  2  3  4  5  6  7
101(T):	[ ][ ][ ]
102(E):	[ ][ ][ ][ ][ ][ ][ ][ ]
...

--2080Ti--  Valid type: 1:s  2:d  4:q  8:e ----
         0  1  2  3  4  5  6  7
171(e):	[x][x][x][x][x][x][x][x]
...
...
...

Total 125 jobs.
```
Use `chk_gpuused <node_name>` to view the specific GPU usage of a node. For example:
```shell
(base)[liuzp@gwork ~]$ chk_gpuused G102
====Node G102====
Wed Oct 30 13:30:52 2024
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.76                 Driver Version: 550.76         CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
...
...
...
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```
The `CUDA Version: 12.4` indicates the highest CUDA version supported by this node. The highest CUDA versions supported by different nodes are summarized below (as of October 2024):
>1080Ti  
All are 12.4
>
>2080Ti  
All are 12.4
>
>3080Ti  
All are 12.4
>
>3090  
118(C): 11.4  
121(C): 11.2  
135(C): 11.4  
136(C): 11.4  
137(C): 11.4  
138(F): 11.4  
All others are 12.4  
>
>A40   
All are 12.4  

Taking the RTX 3090 as an example, the lowest CUDA version among 3090 nodes is 11.2, and the corresponding node identifier is 'C', which means this node supports up to 4-GPU tasks (see the [PBS File Writing section](#22-编写-pbs-文件提交-job) for identifier rules). If your 4-GPU 3090 job is assigned to this node, the CUDA version in your image must not be higher than 11.2, otherwise it will throw an error.

Using 4x RTX 3090 as an example, after determining that the maximum CUDA version is 11.2, determine the PyTorch version by checking the official PyTorch repository. Visit the following link:  
https://download.pytorch.org/whl/cu112/torch  
If you find it inaccessible, lower the CUDA version to 11.1 and visit again:  
https://download.pytorch.org/whl/cu111/torch

Press Ctrl+F to search, enter 'linux', and find your desired version, for example:
>torch-1.10.2+cu111-cp39-cp39-linux_x86_64.whl

This means the PyTorch version is determined to be 1.10.2. Usually, the Python version is also determined at this point; 'cp39' represents Python 3.9

Next, you can create the Docker image and conda environment.
#### 2.1.2. Create the Docker Image
First, go to [Docker Hub](https://hub.docker.com/r/nvidia/cuda/tags), enter '11.1' in the filter tags section, and select the required image, for example:
>11.1.1-cudnn8-devel-ubuntu20.04

<span style="color:red;">It is best to choose a version with 'devel'</span>. You can search online for the differences between 'devel' and 'runtime' versions.

Then, contact the administrator to pull the image to G101. For example:  
![](./imgs/截屏1.png)

Create a folder named `dockertmp` under the `ghome/username` directory. Inside this folder, create a file named `Dockerfile` with the following content:
```shell
FROM nvidia/cuda:11.1.1-cudnn8-devel-ubuntu20.04

WORKDIR / 

ENV TZ=Asia/Shanghai

RUN ln -sf /usr/share/zoneinfo/$TZ /etc/localtime && \
    echo $TZ >/etc/timezone && \
    apt update -y && apt upgrade -y && DEBIAN_FRONTEND=noninteractive apt install -y --no-install-recommends  \
    gcc \
    git \
    git-lfs \
    wget \
    vim \
    libopenmpi-dev \
    openmpi-bin && \
    apt autoremove -y && apt autoclean -y \
    && rm -rf /var/lib/apt/lists/* && rm -rf /tmp/* && rm -rf ~/.cache
ENV PATH="/ghome/liuzp/miniconda3/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_PORT=31893 \
    API_PORT=8000 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8
    
# ENV GRADIO_SERVER_PORT 31893
EXPOSE 31893

# ENV API_PORT 8000
EXPOSE 8000
```
Parts that need modification:
- FROM nvidia/cuda:11.1.1-cudnn8-devel-ubuntu20.04: <span style="color:red;">Critical step: select the base image</span>
- ENV PATH="/ghome/liuzp/miniconda3/bin:${PATH}": <span style="color:red;">Critical step: add the miniconda bin directory to PATH</span>. As mentioned earlier, the image acts like a system; this step tells the system where conda is located.
- Leave other steps unchanged. You can ask ChatGPT about their specific meanings.

Once ready, switch to the g101 node, enter the dockertmp directory, and run the following command to check if the administrator has pulled the required base image:
```shell
(base) [liuzp@gwork ~]$ ssh g101
Last login: Thu Oct 24 14:12:38 2024 from 192.168.9.99
(base) [liuzp@G101 ~]$ cd dockertmp/
(base) [liuzp@G101 dockertmp]$ docker images -a
REPOSITORY                                       TAG       IMAGE ID       CREATED         SIZE
bit:5000/liulei2_thop                            latest    97673c096fea   22 hours ago    9.06GB
...
...
```

If present, run the following command to build the image:
```shell
(base) [liuzp@G101 dockertmp]$ docker build -t bit:5000/<image_name>:<image_tag> .
```
Define `<image_name>:<image_tag>` yourself.

After building, contact the administrator to push the image to the cluster's private repository. Then it can be used on the compute nodes. For example:  
![](./imgs/截屏2.png)  

#### 2.1.3. Create Conda Environment
On the gwork or g101 node, create a conda environment. For example:
```shell
(base) [liuzp@gwork ~]$ conda create -n <env_name> python=3.9 -y
```
Activate the environment:
```shell
(base) [liuzp@gwork ~]$ conda activate <env_name>
```
Install packages like torch:
```shell
(<env_name>) [liuzp@gwork ~]$ pip install --no-cache-dir torch==1.10.2+cu111 -i https://download.pytorch.org/whl/cu111
```
```shell
(<env_name>) [liuzp@gwork ~]$ pip install --no-cache-dir transformers -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```  
If you need to compile and install packages that depend on CUDA, etc., you can enter the container interactively on g101, activate the environment inside the container to compile and install, and then exit the container. The cluster does not save user modifications to the image itself, but packages installed this way will be saved in ghome/username/miniconda3/envs. The specific operation process is similar to [Interactive Code Debugging](#以交互式方式进入容器进行代码调试示例相当于使用-startdcker-命令后手动操作-script_file_path-里的内容)  

### 2.2. Write PBS File and Submit Job
Use tools like WinSCP or FileZilla to copy your code, data, etc., to directories like ghome or gdata. Then, create a folder and write a PBS file named xxxx.pbs with the following content:
```shell
#PBS -N jobname
#PBS -o /ghome/liuzp/mycode/run.out
#PBS -e /ghome/liuzp/mycode/run.err
#PBS -l nodes=1:gpus=4:C
#PBS -r y
#PBS -m abef

SCRIPT_FILE_PATH=/ghome/liuzp/mycode/run.sh
IMAGE_NAME=bit:5000/liuzp_cu111:202410

cd $PBS_O_WORKDIR
echo Time is `date`
echo Directory is $PWD
echo This job runs on following nodes:
echo -n "Node:"
cat $PBS_NODEFILE
echo -n "Gpus:"
cat $PBS_GPUFILE
echo "CUDA_VISIBLE_DEVICES:"$CUDA_VISIBLE_DEVICES

chmod +x $SCRIPT_FILE_PATH
startdocker -P /ghome/liuzp -D /gdata/liuzp \
-u "--ipc=host --shm-size 192G -e HOME=/ghome/liuzp" \
-s $SCRIPT_FILE_PATH \
$IMAGE_NAME


```
Parts that need modification:
1. #PBS -N jobname: jobname is the name of the job
2. #PBS -o /ghome/liuzp/mycode/run.out: specify the output file path
3. #PBS -e /ghome/liuzp/mycode/run.err: specify the error log file path
4. 4:C: the number of GPUs requested and the GPU type. Check using `chk_gpu`. Taking the 3090 as an example, if `chk_gpu` shows `Valid type: 1:A  2:B  4:C  8:F`, it means using one 3090 corresponds to `1:A`, using four 3090s corresponds to `4:C`, and so on.
5. SCRIPT_FILE_PATH=/ghome/liuzp/mycode/run.sh: specify the path to the execution script
6. IMAGE_NAME=bit:5000/liuzp_cu111:202410: specify the image to use
7. startdocker: specifies mount directories. `-P` mounts the user directory, `-D` mounts the data directory, `192G` indicates the requested memory size, and `-e HOME=/ghome/liuzp` sets the user directory as the HOME directory inside the container. <span style="color:red;">Replace 'username' with your actual username everywhere.</span>
8. Leave the rest unchanged. In the PBS file, the execution script, and Python code, it is best to use absolute paths for file read/write operations or when running files.
9. ❗️❗️❗️ Important: When editing the PBS file in vim, there must be one empty line at the end. If editing in VS Code, there must be two empty lines.

Write `SCRIPT_FILE_PATH=/ghome/liuzp/mycode/run.sh` as follows:
```shell
#!/bin/bash
# 指定工作目录
DIR_PATH=/ghome/liuzp/mycode/
cd $DIR_PATH

# 初始化conda
. /ghome/liuzp/.bashrc

# 激活conda环境
conda activate <env_name>

# 运行代码
python run.py
# 这里就跟平时在本地终端运行代码一样了，也可以用 torchrun、accelerate launch 等启动方式 
```

After writing, submit the job:
```shell
(base) [liuzp@gwork pbs]$ qsub xxxx.pbs
```

All done!

## 3. Miscellaneous
### 3.1. Debugging Code
##### Debugging code on the g101 node
```shell
(base) [liuzp@gwork ~]$ ssh g101
Last login: Wed Oct 30 14:36:42 2024 from 192.168.9.99
(base) [liuzp@G101 ~]$
```
##### Check GPU usage using nvidia-smi

##### View currently visible GPUs:
```shell
(base) [liuzp@G101 ~]$ echo $CUDA_VISIBLE_DEVICES
```
##### Specify GPU IDs to use:
```shell
(base) [liuzp@G101 ~]$ export CUDA_VISIBLE_DEVICES="0,1"
```
##### Debug code, which is essentially running the startdocker command from the PBS file directly:
```shell
(base) [liuzp@G101 ~]$ startdocker -P /ghome/liuzp -D /gdata/liuzp -u "--ipc=host --shm-size 64G -e HOME=/ghome/liuzp" -s /ghome/liuzp/mycode/run.sh bit:5000/liuzp_cu111:202410
```
##### View running containers and get the container ID:
```shell
(base) [liuzp@G101 ~]$ docker ps -a
```
##### Stop a running container:
```shell
(base) [liuzp@G101 ~]$ docker stop <container_id>
```
##### Example of entering the container interactively for code debugging (equivalent to manually performing the contents of SCRIPT_FILE_PATH after using the startdcker command):
```shell
# Log in to the g101 node
(base) [liuzp@gwork ~]$ ssh g101
Last login: Wed Oct 30 22:34:07 2024 from 192.168.9.99
# Check GPU usage
(base) [liuzp@G101 ~]$ nvidia-smi
...
# Specify GPU IDs to use. If not specified, one GPU will be assigned randomly.
(base) [liuzp@G101 ~]$ export CUDA_VISIBLE_DEVICES="0,1"
# Enter the container interactively. Using the startdocker command on g101 mounts the user directory by default. You can manually mount the data directory as needed.
# -it indicates interactive startup, -e HOME=/ghome/liuzp sets the user directory as the HOME directory inside the container,
# -c /bin/bash opens a bash command line after starting the container, bit:5000/liuzp_cu111:202410 is the image name used.
(base) [liuzp@G101 ~]$ startdocker -D /gdata/liuzp -u "-it -e HOME=/ghome/liuzp" -c /bin/bash bit:5000/liuzp_cu111:202410
# After entering the container, the command prompt will change to:
I have no name!@a915c03bade3:/$
# Check what's inside the container
I have no name!@a915c03bade3:/$ ls -a
.			  bin	gdata  lib32   mnt   run   tmp
..			  boot	ghome  lib64   opt   sbin  usr
.dockerenv		  dev	home   libx32  proc  srv   var
NGC-DL-CONTAINER-LICENSE  etc	lib    media   root  sys
# You can see all standard Linux directories are present, along with the mounted user directory ghome and data directory gdata.
# At this point, you can run some commands to check the environment inside the image, for example:
I have no name!@a915c03bade3:/$ nvcc -V
I have no name!@a915c03bade3:/$ gcc -v
I have no name!@a915c03bade3:/$ nvidia-smi
# To use conda, initialization is required. Run:
I have no name!@a915c03bade3:/$ . /ghome/liuzp/.bashrc
# Then you can list conda environments. Run:
I have no name!@a915c03bade3:/$ conda env list
# Activate the conda environment. Run:
I have no name!@a915c03bade3:/$ conda activate <env_name>
# Check the torch version. Run:
(<env_name>) I have no name!@a915c03bade3:/$ python -c "import torch; print(torch.__version__)"
# Debug the code
(<env_name>) I have no name!@a915c03bade3:/$ python xxxx/xxx/run.py
```
### 3.2. Managing Jobs
##### View the status of all jobs:
```shell
(base) [liuzp@gwork ~]$ chk_gpu
```
##### View your own job status:
```shell
(base) [liuzp@gwork ~]$ qstat -u $USER
```
##### Cancel a job:
```shell
(base) [liuzp@gwork ~]$ qdel <job_id>
```
##### View node CPU load:
```shell
(base) [liuzp@gwork ~]$ sudo chk_res <node_name>
```
##### View real-time log output for a job:
```shell
(base) [liuzp@gwork ~]$ dockerlog <jobid> 
```
##### View GPU hour usage:
```shell
(base) [liuzp@gwork ~]$ sudo get_report
```
### 3.3. Useful Commands
##### View all images in the private repository:
```shell
(base) [liuzp@gwork ~]$ getallreposimages
```
##### Calculate size of all files/folders (including hidden files):
```shell
(base) [liuzp@gwork ~]$ du -sh .[!.]* * | sort -hr
```

##### Send Notifications:  
Register on [ServerChan](https://sct.ftqq.com/login), obtain the SendKEY, and then you can send notifications to WeChat to get timely job status updates. Some nodes may fail to send notifications, so please monitor the out file promptly.  
Usage example:
```python
def send(title: str, desp: str=''):
    try:
        import requests
        requests.post(url='https://sctapi.ftqq.com/<your_send_key>.send', json={'title': title, 'desp': desp, **{}}, headers={'Content-Type': 'application/json;charset=utf-8'}, timeout=20)
    except Exception as e:
        print("********************** send error **********************")
        print(e)
        print("********************************************************")

def main():
    pass

if __name__ == '__main__':

    send(title="Start train job", desp='<job name>')
    
    try:
        main()
        send(title="Successfully train job", desp='<job name>')
    except Exception as e:
        print("********************* train error **********************")
        print(e)
        print("********************************************************")
        send(title=f"Failed train job", desp='<job name>')
        exit()
```

##### ghome storage limit reached:  
If too many miniconda3 virtual environments cause the ghome storage limit to be reached, you can use symbolic links to move the virtual environments to the gdata directory. [Reference tutorial](https://blog.csdn.net/Better_ava/article/details/134104479)    

##### Clear conda and pip caches:
```shell
(base) [liuzp@gwork ~]$ conda clean -a -y
(base) [liuzp@gwork ~]$ conda clean -p -y
(base) [liuzp@gwork ~]$ pip cache purge
# Add the --no-cache-dir flag directly when using pip, for example:
(<env_name>) [liuzp@gwork ~]$ pip install --no-cache-dir xxx
```

##### pip Mirror Switching:
```shell
# Temporary mirror switch
pip install torch==1.10.2+cu111 -i https://download.pytorch.org/whl/cu111
pip install transformers -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
# Permanent mirror switch
pip install -i https://mirrors.ustc.edu.cn/pypi/simple pip -U
pip config set global.index-url https://mirrors.ustc.edu.cn/pypi/simple
# You can search for other mirrors like Aliyun, Douban, etc. yourself
```
