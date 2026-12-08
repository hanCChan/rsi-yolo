    0: "其他", 
    1: "前挡玻璃遮挡", 
    2: "右向前箭头", 
    3: "右转",
    4: "左向前箭头",
    5: "左掉头", 
    6: "左转", 
    7: "左转或右转",
    8: "左转或掉头", 
    9: "掉头或右转", 
    10: "直行", 
    11: "直行或右转",
    12: "直行或左转", 
    13: "直行或左转或右转", 
    14: "直行或左转或掉头",
    15: "直行或掉头", 
    16: "车辆遮挡", 
    17: "掉头或直行或右转",
    18: "掉头或左转或右转", 
    19: "掉头",

(2026_4)加入前挡风玻璃遮挡(服务于车信VLM)：
/root/paddlejob/workspace/env_run/yangkun/VLG/all_det_datas/dataset/labels_old_2026_4
(2026_8)加入空车道+车信标牌(替换线上车信模型):
/root/paddlejob/workspace/env_run/yangkun/VLG/all_det_datas/dataset/labels

------------------------------------------------------------------------------
2026-11-25更新
gts: 测试集合的标注真值
images: train+val的所有图片
labels: train+val的所有标注
online_res：线上模型关于val的结果
eval_methods: 评估脚本