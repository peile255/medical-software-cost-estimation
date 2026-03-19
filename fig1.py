import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def draw_framework(save_path='figures/1.png'):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('off')

    # 设置坐标轴显示范围，保证元素全在视野内
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)

    # 颜色配置
    colors = {
        'phase_bg': '#4C72B0',    # 深蓝色背景
        'phase_text': 'white',
        'desc_text': '#333333',
        'arrow': '#4C72B0'
    }

    # 块大小
    box_width = 3.2
    box_height = 1.2
    y_center = 2.0
    x_positions = [2, 6, 10]  # 三个框横坐标中心点

    # 统一样式
    desc_style = dict(fontsize=10, color=colors['desc_text'], ha='center', va='center', wrap=True)

    # 画三个阶段框及文字
    phases = [
        ("Preprocessing Phase", "Feature standardization and\ncost decomposition"),
        ("GA-based Hyperparameter\nOptimization", "Evolutionary search for\ninterpretable BP configurations"),
        ("BP Network Training", "Cost prediction integrating\nexplainability metrics")
    ]

    for x, (title, desc) in zip(x_positions, phases):
        # 背景矩形
        rect = patches.FancyBboxPatch((x - box_width/2, y_center - box_height/2), box_width, box_height,
                                      boxstyle="round,pad=0.3", linewidth=0, facecolor=colors['phase_bg'])
        ax.add_patch(rect)
        # 标题
        ax.text(x, y_center + 0.25, title, fontsize=12, fontweight='bold', color=colors['phase_text'], ha='center')
        # 描述
        ax.text(x, y_center - 0.3, desc, **desc_style)

    # 画箭头，带箭头头部，颜色统一
    arrow_props = dict(arrowstyle='-|>', color=colors['arrow'], linewidth=2, shrinkA=0, shrinkB=0)
    # 箭头1：预处理->GA
    ax.annotate('', xy=(x_positions[1] - box_width/2 + 0.1, y_center),
                xytext=(x_positions[0] + box_width/2 - 0.1, y_center), arrowprops=arrow_props)
    # 箭头2：GA->BP
    ax.annotate('', xy=(x_positions[2] - box_width/2 + 0.1, y_center),
                xytext=(x_positions[1] + box_width/2 - 0.1, y_center), arrowprops=arrow_props)

    # 左输入标签
    ax.text(x_positions[0] - box_width/2 - 0.4, y_center, "Medical Software\nProject Data",
            fontsize=11, color='#555555', ha='right', va='center')

    # 右输出标签
    ax.text(x_positions[2] + box_width/2 + 0.4, y_center, "Predicted Cost\n& Explainability",
            fontsize=11, color='#555555', ha='left', va='center')

    # 保存图片
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Framework diagram saved to {save_path}")

if __name__ == "__main__":
    draw_framework()
