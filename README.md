# 我的这一年 · Year in Photos

把想留住的照片放进一个文件夹。给电脑上的 AI 一个链接和这个文件夹的路径，拿回一支有配乐、卡点、片头和片尾的年度短片。

## 复制给你的 AI

```text
请用 https://github.com/WangYeQianger/year-in-photos 把「这里换成我的照片文件夹路径」里的全部照片剪成年终视频。请在本机直接生成 MP4，告诉我保存位置和有没有漏掉的照片。不要上传素材。
```

例如把括号里的内容换成 `D:\照片\这一年` 或 `~/Pictures/这一年`。也可以把文件夹拖进支持本地路径的助手。想让开头写「我的 2026」、结尾写「2027，等你入镜」，就加一句「年份用 2026」。没指定年份也能成片。

**需要能访问照片文件夹、运行本地命令的 AI 助手**，例如在你电脑上运行的 Codex 或 WorkBuddy。首次需要下载仓库和缺少的依赖。只看到聊天消息的网页助手无法读取你电脑上的路径。

## 片子会怎么剪

- **每一张都保留。** 递归读取子文件夹，连拍和内容相同的副本各有自己的镜头。每张可读照片至少有半秒独立清晰展示，回闪和转场另算。数量增加时延长配乐和片长。
- **看画面安排动作。** 相纸飞出，标题稳稳停留 1.8 秒。识别到手机屏幕时可以从屏幕推进下一张，留白合适的拍立得会写上年份或爱心。横竖图和拼图采用不同构图。实际效果取决于照片内容。
- **随片交付出镜清单。** 默认在相册旁新建 `year-film-…` 文件夹，里面的 `album.mp4` 可直接播放，`coverage.csv` 能查每张的出镜时间。原图不改动。
- **照片在本机处理。** 配乐、字体和视觉模型随项目提供，渲染无需 API 密钥。程序不上传相册。使用第三方助手时，请只提供本地路径，避免把照片、抽帧或含文件名的报告发到云端。

支持常见 JPG、PNG、WebP 等静态照片。安装完整依赖后也可以读取 HEIC。动图只用首帧，暂不剪视频片段。视频、坏图及其他未采用的文件会记录在 `inputs.json`。如果每张入片照片都带有同一年的拍摄时间，就用该年份。否则使用「我的这一年」和「明年，等你入镜」。

## 给执行任务的 AI

拿到仓库链接和本地相册路径后，请先读 [SKILL.md](SKILL.md)，在相册外取得完整仓库并运行根目录的 `run.py`。默认直接交付成片，不需要用户再挑照片、填月份、指定画幅或提供音乐。检查实际文件、`inputs.json` 和 `verified.json` 后再报告结果。

### 手动运行

从 [GitHub 下载 ZIP](https://github.com/WangYeQianger/year-in-photos/archive/refs/heads/main.zip) 并解压，或用 Git 克隆。推荐 Python 3.12，Windows 可把 `python3` 换成 `python`。

```sh
git clone --depth 1 https://github.com/WangYeQianger/year-in-photos.git
cd year-in-photos
python3 run.py --check
```

如果检查提示缺依赖，允许联网时执行一次 `python3 run.py --setup`。它使用独立环境，不会读取相册。接下来只需运行一条命令，把示例路径换成你的相册路径。

```sh
python3 run.py "/path/to/album"
```

也可以用已经安装的 [uv](https://docs.astral.sh/uv/) 一条命令准备 Python、安装依赖并导出。

```sh
uv run --no-project --python 3.12 --with-requirements requirements.txt python run.py "/path/to/album"
```

| 选项 | 用途 |
| --- | --- |
| `--year 2026` | 片头写 2026，片尾翻到 2027 |
| `--aspect 9:16` | 指定竖屏，默认按照片自动选画幅 |
| `--order date` 或 `--order name` | 按拍摄时间或相对路径排序 |
| `--out "/path/to/new-folder"` | 指定相册外尚不存在的输出目录 |
| `--size 540` | 快速预览，默认成片短边为 1080 像素 |

默认输出 30 fps 的 H.264 + AAC 视频。程序优先使用可用的系统 FFmpeg，缺少时尝试 [imageio-ffmpeg](https://pypi.org/project/imageio-ffmpeg/) 提供的程序。部分平台可能需要手动安装含 FLAC、libx264、AAC 的 FFmpeg。

在装好依赖的 Python 环境中执行 `python tests/smoke.py`，可以用临时合成图片测试出片、重复照片、损坏文件和排序。详见 [素材来源及许可](assets/NOTICE.md)。


## 许可

原创代码按 [MIT](LICENSE) 开源，可修改和商用，分发代码时请保留版权和许可声明。模型、字体和配乐见 [素材说明](assets/NOTICE.md)。照片归各自的权利人所有。
