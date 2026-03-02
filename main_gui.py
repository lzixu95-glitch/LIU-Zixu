# main_gui.py
import tkinter as tk
from tkinter import messagebox, ttk
import time
import threading
import numpy as np
from maze_env import MazeEnv
from q_learning import QLearningAgent

CELL_SIZE = 50


class MazeGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Q-learning 迷宫游戏 - 无重复路径版")
        self.env = MazeEnv()
        self.agent = QLearningAgent(n_states=100)
        self.human_mode = True
        self.player_pos = self.env.start
        self.score = 0
        self.path_history = []
        self.is_trained = False
        self.training_thread = None
        self.stop_training = False

        # 创建界面
        self.setup_ui()

    def setup_ui(self):
        """设置用户界面"""
        # 主画布
        self.canvas = tk.Canvas(self.root, width=500, height=500, bg='white')
        self.canvas.pack()

        # 控制按钮框架
        self.btn_frame = tk.Frame(self.root)
        self.btn_frame.pack(pady=10)

        # 按钮
        self.reset_btn = tk.Button(self.btn_frame, text="🔄 重置游戏", command=self.reset_game)
        self.reset_btn.grid(row=0, column=0, padx=5)

        self.train_btn = tk.Button(self.btn_frame, text="⚡ 训练AI", command=self.start_training)
        self.train_btn.grid(row=0, column=1, padx=5)

        self.ai_btn = tk.Button(self.btn_frame, text="🤖 AI演示", command=self.run_ai, state='disabled')
        self.ai_btn.grid(row=0, column=2, padx=5)

        # 进度条
        self.progress = ttk.Progressbar(self.root, length=400, mode='determinate')

        # 信息标签
        self.info_label = tk.Label(self.root, text="🎮 使用方向键移动！先点击【训练AI】", fg="blue")
        self.info_label.pack(pady=5)

        # 分数显示
        self.score_label = tk.Label(self.root, text="得分: 0", font=("Arial", 12))
        self.score_label.pack()

        self.draw_maze()
        self.bind_keys()

    def bind_keys(self):
        """绑定键盘事件"""
        self.root.focus_set()
        self.root.bind("<Up>", lambda e: self.move_player(0))
        self.root.bind("<Down>", lambda e: self.move_player(1))
        self.root.bind("<Left>", lambda e: self.move_player(2))
        self.root.bind("<Right>", lambda e: self.move_player(3))

    def draw_maze(self):
        """绘制迷宫"""
        self.canvas.delete("all")

        # 绘制网格和特殊格子
        for i in range(10):
            for j in range(10):
                x1, y1 = j * CELL_SIZE, i * CELL_SIZE
                x2, y2 = x1 + CELL_SIZE, y1 + CELL_SIZE

                color = "white"
                text = ""
                outline = "gray"

                # 检查是否已访问（显示为浅灰色）
                if (i, j) in self.env.visited and (i, j) != self.env.start:
                    color = "#F0F0F0"

                if (i, j) == self.env.start:
                    color = "#90EE90"
                    text = "🚀"
                elif (i, j) == self.env.goal:
                    color = "#FFB6C1"
                    text = "🎯"
                elif self.env.grid[i, j] == 5:
                    color = "#FFFFE0"
                    text = "+5"
                elif self.env.grid[i, j] == -3:
                    color = "#FFD700"
                    text = "-3"

                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline=outline)
                if text:
                    self.canvas.create_text(x1 + 25, y1 + 25, text=text, font=("Arial", 10))

        # 绘制玩家
        px, py = self.player_pos
        self.canvas.create_oval(py * 50 + 5, px * 50 + 5, py * 50 + 45, px * 50 + 45,
                                fill="blue", outline="darkblue", width=2)

    def move_player(self, action):
        """玩家移动"""
        if not self.human_mode:
            return

        new_pos, reward, done = self.env.step(self.player_pos, action)

        # 检查是否重复访问并提示
        if new_pos in self.env.visited and new_pos != self.env.start:
            self.info_label.config(text="⚠️ 重复访问！-2分", fg="red")
            self.root.after(1000, lambda: self.info_label.config(text="继续移动...", fg="blue"))

        self.player_pos = new_pos
        self.score += reward

        self.score_label.config(text=f"得分: {self.score}")
        self.draw_maze()

        if done:
            self.human_mode = False
            messagebox.showinfo("🎉 成功！", f"你到达终点！最终得分：{self.score}")
            self.ai_btn.config(state='normal')
            self.info_label.config(text="✅ 现在可以点击【AI演示】看最优路径！")

    def start_training(self):
        """开始训练AI"""
        self.progress.pack(pady=5)
        self.progress['value'] = 0
        self.info_label.config(text="⏳ AI训练中，请稍候...")
        self.train_btn.config(state='disabled')

        # 在新线程中运行训练
        self.training_thread = threading.Thread(target=self.train_q_learning)
        self.training_thread.daemon = True
        self.training_thread.start()

        # 启动进度更新
        self.update_training_progress()

    def update_training_progress(self):
        """更新训练进度显示"""
        if hasattr(self, 'current_episode') and hasattr(self, 'total_episodes'):
            progress = (self.current_episode / self.total_episodes) * 100
            self.progress['value'] = progress

        if self.training_thread and self.training_thread.is_alive():
            self.root.after(100, self.update_training_progress)
        else:
            self.progress.pack_forget()

    def train_q_learning(self):
        """Q-learning训练算法"""
        total_episodes = 1000
        self.total_episodes = total_episodes

        for episode in range(total_episodes):
            if self.stop_training:
                break

            self.current_episode = episode
            pos = self.env.reset()  # 这会清空visited
            done = False
            episode_reward = 0

            while not done:
                state = self.env.get_state(pos)
                action = self.agent.choose_action(state)
                next_pos, reward, done = self.env.step(pos, action)
                next_state = self.env.get_state(next_pos)

                self.agent.learn(state, action, reward, next_state, done)
                pos = next_pos
                episode_reward += reward

            # 每100轮更新一次界面
            if episode % 100 == 0:
                self.root.after(0, lambda: self.info_label.config(
                    text=f"⏳ 训练中... {episode}/{total_episodes}轮"))

        if not self.stop_training:
            self.is_trained = True
            self.root.after(0, self.training_complete)

    def training_complete(self):
        """训练完成后的界面更新"""
        self.progress.pack_forget()
        self.train_btn.config(state='normal')
        self.ai_btn.config(state='normal')
        self.info_label.config(text="✅ AI训练完成！现在可以用方向键玩")
        messagebox.showinfo("训练完成", "AI训练完成！现在可以自己玩或者看AI演示")

    def run_ai(self):
        """AI演示最优路径"""
        if not self.is_trained:
            messagebox.showwarning("⚠️ 注意", "请先训练AI！")
            return

        # 重置环境但保留训练好的Q表
        original_env = self.env
        self.env = MazeEnv()
        self.env.grid = original_env.grid.copy()  # 保持相同的地图

        self.info_label.config(text="🤖 AI演示最优路径中...")
        pos = self.env.start
        ai_score = 0
        steps = 0

        while pos != self.env.goal and steps < 100:
            state = self.env.get_state(pos)
            action = np.argmax(self.agent.q_table[state])  # 贪心策略
            pos, reward, done = self.env.step(pos, action)
            ai_score += reward
            steps += 1

            # 显示重复访问提示
            if pos in self.env.visited and pos != self.env.start:
                self.info_label.config(text=f"⚠️ AI重复访问！步数: {steps}", fg="orange")

            # 更新显示
            self.player_pos = pos
            self.draw_maze()
            self.score_label.config(text=f"AI得分: {ai_score}")
            self.root.update()
            time.sleep(0.4)

            if done:
                break

        messagebox.showinfo("🤖 AI演示结果",
                            f"AI演示完成！\n"
                            f"最终得分: {ai_score}\n"
                            f"步数: {steps}\n"
                            f"重复访问次数: {len([p for p in self.env.visited if self.env.visited.count(p) > 1])}")

        # 恢复原始环境
        self.env = original_env

    def reset_game(self):
        """重置游戏"""
        self.human_mode = True
        self.player_pos = self.env.start
        self.score = 0
        self.env = MazeEnv()  # 全新地图
        self.score_label.config(text="得分: 0")
        self.draw_maze()
        self.info_label.config(text="🎮 新游戏开始！使用方向键移动")
        self.ai_btn.config(state='disabled')
        self.is_trained = False


if __name__ == "__main__":
    root = tk.Tk()
    app = MazeGUI(root)
    root.mainloop()
