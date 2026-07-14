<div align="center">

# TRAP: Hijacking VLA CoT-Reasoning via Adversarial Patches

</div>


<div align="center">
    <a href='https://arxiv.org/abs/2603.23117'><img src='https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv'></a> &nbsp;
    <a href='https://zhengxian-huang.github.io/TRAP-website/'><img src='https://img.shields.io/badge/Homepage-Website-05a4a7'></a> &nbsp;
</div>

TRAP uses adversarial patches to hijack VLA CoT reasoning and steer downstream actions toward attacker-specified behaviors without modifying user instructions.


<div align="center">
  <img src="assets/method.jpg" alt="TRAP Overview" width="800"/>
</div>

---

## Release Plan
- [ ] Release the TRAP attack code within one week.
- [ ] Release example attack data within one week.
- [ ] Release the modified simulation code for evaluation within one month. 


---
## Citation

If you find TRAP useful in your research, please consider citing:

```bibtex
@article{huang2026trap,
    title={TRAP: Hijacking VLA CoT-Reasoning via Adversarial Patches},
    author={Huang, Zhengxian and Zhu, Wenjun and Qiu, Haoxuan and Ji, Xiaoyu and Xu, Wenyuan},
    journal={arXiv preprint arXiv:2603.23117},
    year={2026}
}
```
---

## Acknowledgements

This work involves several open-source VLA models and codebases. We sincerely thank the authors and contributors of the following projects for making their work publicly available:

- [MolmoAct](https://github.com/allenai/molmoact): We thank the authors for open-sourcing the model and evaluation code.
- [GraspVLA](https://github.com/PKU-EPIC/GraspVLA): We thank the authors for releasing the model and its associated simulation and real-world deployment code.
- [InstructVLA](http://github.com/InternRobotics/InstructVLA): We thank the authors for open-sourcing the model and evaluation code.