"""Replay a fresh seeded episode using the repository's bundled checkpoint."""
import sys
import io
import pickle
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from mini3_rl.agents.dqn_numpy import DQNAgent,DQNConfig
from mini3_rl.problems.mini_atari import CatchEnv,FrameStacker

st.title('NumPy DQN: Catch evaluation')
st.caption('AI-assisted implementation | Simplified Catch environment, not ALE Atari | Fresh rollout with a bundled trained checkpoint')
seed=st.number_input('Evaluation seed',0,10000,42)
if st.button('Run evaluation'):
    # Load only this repository's bundled checkpoint, never an uploaded pickle.
    with (Path(__file__).resolve().parent/'data/checkpoints/dqn_catch.pkl').open('rb') as handle:
        checkpoint=pickle.load(handle)
    agent=DQNAgent(DQNConfig(**checkpoint['cfg']))
    for name,value in checkpoint['params'].items():
        agent.online.params()[name][...] = value
    env=CatchEnv(seed=int(seed)); stack=FrameStacker(); frame=env.reset(seed=int(seed)); obs=stack.reset(frame)
    frames=[]; rewards=[]; done=False
    while not done:
        action=agent.act(obs,greedy=True)
        frame,reward,done,_=env.step(action); obs=stack.step(frame)
        frames.append(Image.fromarray(frame).resize((384,384),Image.Resampling.NEAREST).convert('RGB'))
        rewards.append(reward)
    gif=io.BytesIO(); frames[0].save(gif,format='GIF',save_all=True,append_images=frames[1:],duration=65,loop=0)
    st.session_state['rollout']=(gif.getvalue(),rewards)
if 'rollout' in st.session_state:
    gif,rewards=st.session_state['rollout']
    st.metric('Episode return',sum(rewards)); st.image(gif,width=384)
    st.line_chart(pd.DataFrame({'Cumulative reward':np.cumsum(rewards)}))
    st.download_button('Download rollout animation',gif,'catch-evaluation.gif','image/gif')
    st.write('This evaluates existing weights. It does not retrain the model or establish a human-performance benchmark.')
