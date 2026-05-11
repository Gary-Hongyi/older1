import os
import json
import numpy as np
import glob
import sys
import zlib
import base64
from collections import OrderedDict
from copy import deepcopy
from agent_diy.conf.conf import GameConfig
# from agent_diy.feature.rule_action import RULES
import zipfile

FILTER_FEATURE = [
    'frame_no',
    'emy_id',
    'legal_action',
    'sub_action_mask',
    'action',
    'reward',
    # 'src_legal_action'
    # 'rule',
    # 'enemy_hero',
    # 'combo_state',
    'my_hero_cmd',
    'opponent_hero_cmd',
    'my_hero',
    'npcs',
    'bullets',
    'cake',
    'net_prob',

]


def compress_to_base64(input_string):
    """
    压缩字符串并将结果转换为 Base64 格式。
    :param input_string: 要压缩的原始字符串
    :return: Base64 编码的压缩数据
    """
    # 将字符串转换为字节
    byte_data = input_string.encode('utf-8')
    
    # 压缩字节数据
    compressed_data = zlib.compress(byte_data)
    
    # 使用 base64 对压缩后的数据进行编码
    compressed_base64 = base64.b64encode(compressed_data)
    
    # 返回 Base64 编码后的字符串
    return compressed_base64.decode('utf-8')

def decompress_from_base64(base64_string):
    """
    将 Base64 格式的压缩数据还原为原始字符串。
    :param base64_string: Base64 编码的压缩数据
    :return: 解压缩后的原始字符串
    """
    # 使用 base64 解码为压缩的字节数据
    compressed_data = base64.b64decode(base64_string)
    
    # 解压缩字节数据
    decompressed_data = zlib.decompress(compressed_data)
    
    # 将字节数据转换回字符串
    return decompressed_data.decode('utf-8')


def initialize_directory(directory='debug/'):
    """
    初始化.ppo/debug/ 目录，若是第一帧，那么就清空当前目录
    """
    # 如果目录不存在，先创建目录
    if not os.path.exists(directory):
        os.makedirs(directory)
    else:
        # 清空目录
        files = glob.glob(os.path.join(directory, '*'))
        for f in files:
            os.remove(f)
    # 设置全局标志，表示已经清理过目录
    directory_initialized = True
    print(f"初始化：清空了 {directory} 目录。")


def convert_numpy_types(obj):
    """
    递归地将包含 numpy 类型的对象转换为原生 Python 数据类型。
    
    :param obj: 任意 Python 对象
    :return: 转换后的对象
    """
    # 处理 numpy 的整数类型
    if isinstance(obj, np.integer):
        return int(obj)
    # 处理 numpy 的浮点数类型
    elif isinstance(obj, np.floating):
        return float(obj)
    # 处理 numpy 的数组类型，转换为 Python 的列表
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    # 如果是字典，则递归地处理字典中的每一个值
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    # 如果是列表，则递归地处理列表中的每一个元素
    elif isinstance(obj, list):
        return [convert_numpy_types(i) for i in obj]
    # 如果都不是，直接返回该对象
    else:
        return obj


def safe_save_to_json(data, filepath):
    """
    将数据安全地保存到 JSON 文件中。
    1. 先写入到一个临时文件。
    2. 再将临时文件重命名为目标文件。
    
    :param data: 需要保存的数据
    :param filepath: 目标文件路径
    """
    # 生成临时文件名
    temp_filepath = filepath + ".tmp"
    
    try:
        # 写入数据到临时文件
        with open(temp_filepath, "w", encoding="utf-8") as temp_file:
            temp_file.write(data)
        
        # 将临时文件重命名为目标文件（原子操作，确保文件完整）
        os.replace(temp_filepath, filepath)
        print(f"安全保存：{filepath} 完成。")
    except Exception as e:
        print(f"保存失败：{e}")



def format_json(obj, indent_level=0, max_elements_per_line_dict=10, max_elements_per_line_list=18*2):
    """
    Recursively format JSON objects according to specific rules:
    - Lists with only numbers are printed on one line if they are short.
    - If a list of numbers is too long, it is split into multiple lines without breaking numbers.
    - Dictionaries with only number values are printed on one line.
    - Other lists and dictionaries are formatted with indentation.
    """
    indent_space = '    '  # 4 spaces per indent level
    current_indent = indent_space * indent_level
    next_indent = indent_space * (indent_level + 1)

    def format_value(v):
        """
        Helper function to format values:
        - For floats, ensure exactly 3 decimal places, padded if necessary.
        """
        if isinstance(v, float):
            if v - int(v) == 0:
                return "{:.5f}".format(v)
                # return "{:<3}".format(int(v))  # 将整数左对齐，宽度为3
                # return "{:>3}".format(int(v))  # 将整数右对齐，宽度为3
                # return str(int(v))
            return "{:.5f}".format(v)  # Convert float to a string with exactly 3 decimal places
        else:
            return json.dumps(v, ensure_ascii=False)  # Use json.dumps for other types
        
    if isinstance(obj, dict):

        # Check if all values are numbers
        if all(isinstance(v, (int, float, bool ,str)) for v in obj.values()):
            # Print the dict on one line
            
            items = ', '.join(f'"{k}": {format_value(v)}' for k, v in obj.items())
            return '{' + items + '}'
        else:
            # Format each key-value pair with indentation
            items = []
            for key, value in obj.items():
                formatted_value = format_json(value, indent_level + 1)
                items.append(f'\n{next_indent}"{key}": {formatted_value}')
            return '{' + ','.join(items) + f'\n{current_indent}}}'
    elif isinstance(obj, list):
        # Check if all elements are numbers
        if all(isinstance(x, (int, float, bool ,str)) for x in obj):
            if len(obj) <= max_elements_per_line_list:
                # Print the list on one line
                elements = ', '.join(f'{format_value(x)}'  for x in obj)
                return '[' + elements + ']'
            else:
                # Split the list into chunks and format each chunk
                items = []
                for i in range(0, len(obj), max_elements_per_line_list):
                    chunk = obj[i:i + max_elements_per_line_list]
                    elements = ', '.join(f'{format_value(x)}' for x in chunk)
                    items.append(f'\n{next_indent}{elements}')
                return '[' + ','.join(items) + f'\n{current_indent}]'
        else:
            # Format each element with indentation
            items = []
            for item in obj:
                formatted_item = format_json(item, indent_level + 1)
                items.append(f'\n{next_indent}{formatted_item}')
            return '[' + ','.join(items) + f'\n{current_indent}]'
    else:
        # Simple types
        return json.dumps(obj, ensure_ascii=False)
    
    
def convert_numpy_types(obj):
    """
    递归地将包含 numpy 类型的对象转换为原生 Python 数据类型。
    
    :param obj: 任意 Python 对象
    :return: 转换后的对象
    """
    # 处理 numpy 的整数类型
    if isinstance(obj, np.integer):
        return int(obj)
    # 处理 numpy 的浮点数类型
    elif isinstance(obj, np.floating):
        return float(obj)
    # 处理 numpy 的数组类型，转换为 Python 的列表
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    # 如果是字典，则递归地处理字典中的每一个值
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    # 如果是列表，则递归地处理列表中的每一个元素
    elif isinstance(obj, list):
        return [convert_numpy_types(i) for i in obj]
    # 如果都不是，直接返回该对象
    else:
        return obj
        
def split_observation_into_chunks(tmplist):
    """
    根据给定的模式，将 observation 列表分割成多个子列表。
    """
    # observation   pattern = [102, 133, 102, 133, 14, 72, 72, 36, 36, 5, 20]
    pattern = [102, 133, 102, 133, 14, 18,18,18,18,   18,18,18,18  , 18,18, 18,18, 5, 20]
    note = [
        'Main_camp_hero_state_common_feature  102维  我方英雄特征',
        'Main_camp_hero_private_feature   133维 我方英雄私有特征 鲁班第几次普攻',
        'Enemy_camp_hero_state_common_feature  102维  敌方英雄特征',
        'Enemy_camp_hero_private_feature 133维  敌方英雄私有特征 鲁班第几次普攻',
        'Public_feature  14维 公共特征 敌方小兵是否在我方塔下',
        'Main_camp_soldier_feature 18*4维 我方小兵 位置 血量',
        '',
        '',
        '',
        'Enemy_camp_soldier_feature 18*4维 敌方小兵 位置 血量',
        '',
        '',
        '',
        'Main_camp_organ_feature 18*2维 我方防御塔血量，位置',
        '',
        'Enemy_camp_organ_feature 18*2维 敌方防御塔血量，位置',
        '',
        'Global_feature 5维 当前游戏处于前中后哪个时期',
        'demo_custom_feature 20维 自定义特征示例 (20维 hero id)',
    ]
    chunks = []
    index = 0
    pattern_index = 0
    
    while index < len(tmplist):
        # 依照当前模式的大小进行分割
        chunk_size = pattern[pattern_index % len(pattern)]
        tmpnote = note[pattern_index % len(pattern)]
        slice = tmplist[index:index + chunk_size]
        slice.append(tmpnote)
        chunks.append(slice)
        index += chunk_size
        pattern_index += 1
    return chunks

        
def split_legal_action_into_chunks(tmplist):
    """
    根据给定的模式，将 observation 列表分割成多个子列表。
    """
    # observation   pattern = [102, 133, 102, 133, 14, 72, 72, 36, 36, 5, 20]
    pattern = [12, 16, 16, 16,16, 9,9,9,9, 9,9,9,9, 9,9,9,9]
    prenote = [
        '当前可执行动作: ',
        'movX',
        'movY',
        'skillX',
        'skillY',
        '发呆',
        '发呆',
        '若移动  可指定: ',
        '若平A:  可指定: ',
        '若1技能 可指定: ',
        '若2技能 可指定: ',
        '若3技能 可指定: ',
        '若治疗术 可指定:',
        '若闪现: 可指定: ',
        '若回城: 可指定: ',
        '若4技能 可指定: ',
        '若装备技能:可指定:', 
    ]
    note = [
        ["默认1", "默认2", "移动 ", "平A ", "1技能 ", "2技能 ", "3技能(大招) ", "治疗 ", "闪现 ", "回城 ", "4技能 ", "装备技能 "],
        ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", ""],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
    ]
    chunks = []
    index = 0
    pattern_index = 0
    
    while index < len(tmplist):
        # 依照当前模式的大小进行分割
        chunk_size = pattern[pattern_index % len(pattern)]
        tmpprenote = prenote[pattern_index % len(pattern)]
        tmpnote = note[pattern_index]
        slice = tmplist[index:index + chunk_size]
        slice_annotations = [f"{tmpnote[i]}" if int(value) == 1 else "" for i, value in enumerate(slice)]
        annotation_str = ''.join(slice_annotations)
        annotation_str = tmpprenote + annotation_str
        slice.append(annotation_str)
        chunks.append(slice)
        index += chunk_size
        pattern_index += 1
    return chunks

def compress_hero_commands(my_hero_cmds, opponent_hero_cmds):
    """
    压缩英雄命令信息
    """
    # 英雄名称映射（用于压缩）
    hero_name_to_id = {"后羿": 0, "李元芳": 1, "虞姬": 2, "未知英雄": 3}
    
    # 命令类型映射
    cmd_type_map = {
        "升级技能": 0, "停止移动": 1, "普通攻击": 2, 
        "向某个位置移动": 3, "向某个方向移动": 4, 
        "指向性技能": 5, "指定性技能": 6, "当前技能未知": 7
    }
    
    def compress_hero_cmd(hero_cmds):
        if not hero_cmds:
            return []
            
        # 解析状态信息
        status_info = hero_cmds[0][0] if hero_cmds else ""
        hero_type = 0 if "己方" in status_info else 1  # 0=己方, 1=对方
        
        # 提取英雄名称
        hero_name_id = 3  # 默认未知英雄
        for name, name_id in hero_name_to_id.items():
            if name in status_info:
                hero_name_id = name_id
                break
        
        # 提取behav_mode（状态值）
        behav_mode = 0
        if "当前状态为:" in status_info:
            try:
                behav_mode = int(status_info.split("当前状态为:")[1].split(",")[0].strip())
            except:
                behav_mode = 0
        
        # 压缩命令列表
        compressed_cmds = []
        for i in range(1, len(hero_cmds)):
            cmd_info = hero_cmds[i][0]
            cmd_type = 7  # 默认未知
            
            for cmd_name, cmd_id in cmd_type_map.items():
                if cmd_name in cmd_info:
                    cmd_type = cmd_id
                    break
            
            # 提取命令参数（如果有的话）
            cmd_param = ""
            if " " in cmd_info:
                cmd_param = cmd_info.split(" ", 1)[1] if len(cmd_info.split(" ", 1)) > 1 else ""
            
            compressed_cmds.append([cmd_type, cmd_param])
        
        return [hero_type, hero_name_id, behav_mode, compressed_cmds]
    
    result = []
    if my_hero_cmds:
        result.append(compress_hero_cmd(my_hero_cmds))
    if opponent_hero_cmds:
        result.append(compress_hero_cmd(opponent_hero_cmds))
    
    return result

def decompress_hero_commands(compressed_hero_cmds):
    """
    还原英雄命令信息
    """
    # 还原映射
    hero_id_to_name = {0: "后羿", 1: "李元芳", 2: "虞姬", 3: "未知英雄"}
    cmd_id_to_type = {
        0: "升级技能", 1: "停止移动", 2: "普通攻击", 
        3: "向某个位置移动", 4: "向某个方向移动", 
        5: "指向性技能", 6: "指定性技能", 7: "当前技能未知"
    }
    
    def decompress_hero_cmd(compressed_cmd):
        if not compressed_cmd:
            return []
            
        hero_type, hero_name_id, behav_mode, compressed_cmds = compressed_cmd
        
        # 还原英雄类型和名称
        hero_type_str = "己方" if hero_type == 0 else "对方"
        hero_name = hero_id_to_name.get(hero_name_id, "未知英雄")
        
        # 生成状态描述信息
        hero_status_info = [f"{hero_type_str}{hero_name} 当前状态为: {behav_mode}, 前一个状态执行的指令列表为: "]
        
        # 还原命令列表
        command_list = [hero_status_info]
        for cmd_type, cmd_param in compressed_cmds:
            cmd_type_str = cmd_id_to_type.get(cmd_type, "当前技能未知")
            if cmd_param:
                cmd_info = [f"{cmd_type_str} {cmd_param}"]
            else:
                cmd_info = [cmd_type_str]
            command_list.append(cmd_info)
        
        return command_list
    
    my_hero_cmds = []
    opponent_hero_cmds = []
    
    for compressed_cmd in compressed_hero_cmds:
        if not compressed_cmd:
            continue
            
        hero_type = compressed_cmd[0]
        decompressed_cmd = decompress_hero_cmd(compressed_cmd)
        
        if hero_type == 0:  # 己方
            my_hero_cmds = decompressed_cmd
        else:  # 对方
            opponent_hero_cmds = decompressed_cmd
    
    return my_hero_cmds, opponent_hero_cmds

def process_hero_commands(state_dict, compress = False):
    my_hero_id = state_dict['player_id']
    frame_state = state_dict['frame_state']
    my_hero_cmds = []
    opponent_hero_cmds = []

    # 英雄 ID 与名称的映射
    hero_config_map = {
        169: "后羿",
        173: "李元芳",
        174: "虞姬"
    }

    for hero_idx in range(2):  # 遍历己方和对方的英雄
        hero_info = frame_state['hero_states'][hero_idx]
        hero_id = hero_info['player_id']
        hero_type = '己方' if hero_id == my_hero_id else '对方'

        # 读取英雄的 config_id 并判断英雄名称
        config_id = hero_info['actor_state']['config_id']
        hero_name = hero_config_map.get(config_id, "未知英雄")

        # 读取英雄的 behav_mode（当前状态）
        behav_mode = hero_info['actor_state']['behav_mode']

        # 生成当前状态描述信息
        hero_status_info = [f"{hero_type}{hero_name} 当前状态为: {behav_mode}, 前一个状态执行的指令列表为: "]

        # 初始化命令列表
        command_list = [hero_status_info]

        # 检查是否存在 'real_cmd' 字段
        if 'real_cmd' in hero_info:
            for command in hero_info['real_cmd']:
                command_type = command['command_type']
                if command_type == 'COMMAND_TYPE_LearnSkill':
                    cmd_info = [f"升级技能 {str(command['learn_skill'])}"]
                elif command_type == 'COMMAND_TYPE_MoveStop':
                    cmd_info = [f"停止移动"]
                elif command_type == 'COMMAND_TYPE_AttackCommon':
                    cmd_info = [f"普通攻击 {str(command['attack_common'])}"]
                elif command_type == 'COMMAND_TYPE_MovePos':
                    cmd_info = [f"向某个位置移动 {str(command['move_pos'])}"]
                elif command_type == 'COMMAND_TYPE_MoveDir':
                    cmd_info = [f"向某个方向移动 {str(command['move_dir'])}"]
                elif command_type == 'COMMAND_TYPE_DirSkill':
                    cmd_info = [f"指向性技能 {str(command['dir_skill'])}"]
                elif command_type == 'COMMAND_TYPE_ObjSkill':
                    cmd_info = [f"指定性技能 {str(command['obj_skill'])}"]
                else:
                    cmd_info = [f"当前技能未知 {str(command)}"]
                    continue  # 如果命令类型不匹配, 则跳过

                command_list.append(cmd_info)

        # 根据英雄类型存储指令信息
        if hero_type == '己方':
            my_hero_cmds = command_list
        else:
            opponent_hero_cmds = command_list

    if compress:
        # 压缩命令信息
        compressed_cmds = compress_hero_commands(my_hero_cmds, opponent_hero_cmds)
        
        # 增加压缩后的命令信息到 state_dict
        return compressed_cmds
    else:
        # 保留原始信息用于兼容性
        return my_hero_cmds, opponent_hero_cmds


def add_annotation_to_action(actionlist, sub_action_mask_list):
    """
    为 action 添加注释。
    """
    a1 = ["发呆", "发呆", "移动 ", "平A ", "1技能 ", "2技能 ", "3技能(大招) ", "治疗 ", "闪现 ", "回城 ", "4技能 ", "装备技能 "]
    a2 = ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "]

    
    tmplist = actionlist.copy()
    actionlist = []
    actionlist.append(tmplist)
    action,movX,movY,skillX,skillY,target = tmplist[0],tmplist[1],tmplist[2],tmplist[3],tmplist[4],tmplist[5]

        # 初始化要打印的字符串
    action_str = ""
    # 根据条件判断是否打印各个变量
    if sub_action_mask_list[action][0] == 1:
        action_str += f"即将执行={a1[action]}"
    if sub_action_mask_list[action][1] == 1:
        action_str += f", movx={movX}"
    if sub_action_mask_list[action][2] == 1:
        action_str += f", movy={movY}"
    if sub_action_mask_list[action][3] == 1:
        action_str += f", skillx={skillX}"
    if sub_action_mask_list[action][4] == 1:
        action_str += f", skilly={skillY}"
    if sub_action_mask_list[action][5] == 1:
        action_str += f", target={a2[target]}"
    actionlist.append([action_str])

    return actionlist
    
    
def split_sub_action_mask_into_chunks(tmplist):
    """
    根据给定的模式，将 observation 列表分割成多个子列表。
    """
    prenote = [
        '若默认1 ',
        '若默认2 ',
        '若移动  action 6 维里面只有如下的有意义: ',
        '若平A:  action 6 维里面只有如下的有意义: ',
        '若1技能 action 6 维里面只有如下的有意义: ',
        '若2技能 action 6 维里面只有如下的有意义: ',
        '若3技能 action 6 维里面只有如下的有意义: ',
        '若治疗术 action 6 维里面只有如下的有意义: ',
        '若闪现: action 6 维里面只有如下的有意义: ',
        '若回城: action 6 维里面只有如下的有意义: ',
        '若4技能 action 6 维里面只有如下的有意义: ',
        '若装备技能:action 6 维里面只有如下的有意义: ', 
    ]
    note = [
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
    ]
    chunks = []
    index = 0
    pattern_index = 0
    
    for pattern_index in range(12):
        # 依照当前模式的大小进行分割
        tmpprenote = prenote[pattern_index]
        tmpnote = note[pattern_index]
        slice = tmplist[pattern_index]
        slice_annotations = [f"{tmpnote[i]}" if int(value) == 1 else "" for i, value in enumerate(slice)]
        annotation_str = ''.join(slice_annotations)
        annotation_str = tmpprenote + annotation_str
        slice.append(annotation_str)
        chunks.append(slice)
    return chunks


# 把一个列表转int
def trans_float_to_int(obj):
    for i in range(len(obj)):
        if isinstance(obj[i], (float,int)):
            obj[i] = int(obj[i])
    return obj

def getHeroId(hero_state):
    tmpdict = OrderedDict()
    actor_state = hero_state['actor_state']
    config_id = [actor_state['config_id']]
    runtime_id = [actor_state['runtime_id']]
    return config_id, runtime_id

def hash(way, value, name):

    hero_configID = {133,199,508}
    hero_configID_to_index = {value: idx for idx, value in enumerate(sorted(hero_configID))}
    hero_configID_from_index = {idx: value for value, idx in hero_configID_to_index.items()}

    # 原始集合
    skill_configIDvalues = {0, 50820, 13320, 50830, 50831, 13330, 90003, 90005, 19900, 19901, 19903, 19904, 19905, 19910, 19911, 19915, 19920, 19921, 19925, 19930, 19931, 19935, 199010, 199020, 50800, 50801, 50802, 80115, 13300, 13301, 13302, 50805, 50804, 50803, 50810, 50811, 13310}
    skill_configID_to_index = {value: idx for idx, value in enumerate(sorted(skill_configIDvalues))}
    skill_configID_from_index = {idx: value for value, idx in skill_configID_to_index.items()}

    buff_configIDvalues = {199200, 133200, 508000, 508001, 508010, 508020, 133250, 199301, 133260, 133300, 914110, 133310, 508100, 133320, 133330, 911580, 911581, 199900, 133350, 199910, 508140, 508141, 508150, 508151, 508152, 11001, 11002, 508160, 508161, 11010, 508162, 508170, 133390, 10000, 508180, 911352, 10010, 10014, 914210, 914211, 199970, 508200, 508201, 500009, 508210, 508211, 133950, 133951, 914250, 50000, 199000, 199001, 912230, 131956, 508290, 508291, 133000, 133001, 199050, 133010, 133011, 199060, 911260, 133020, 199070, 90015, 90019, 90025, 911290, 508350, 508351, 508360, 133090, 911330, 911332, 508391, 133100, 911340, 199150, 911342, 199160, 911358}
    buff_configID_to_index = {value: idx for idx, value in enumerate(sorted(buff_configIDvalues))}
    buff_configID_from_index = {idx: value for value, idx in buff_configID_to_index.items()}

    cooldown_max_values = {0, 9600, 6800, 13600, 20000, 10400, 7200, 25000, 14000, 561, 7600, 10800, 693, 35000, 825, 957, 120000, 40000, 24000, 11200, 8000, 7500, 7000, 60000, 12000, 8800, 6500, 1000, 495, 6000, 627, 759, 11000, 891, 1023}
    cooldown_max_to_index = {value: idx for idx, value in enumerate(sorted(cooldown_max_values))}
    cooldown_max_from_index = {idx: value for value, idx in cooldown_max_to_index.items()}

    max_hp_values = {3594, 7182, 4623, 4118, 3096, 5657, 3097, 2596, 1574, 2087, 4652, 4146, 5695, 1607, 2122, 3173, 2663, 3693, 3695, 3696, 4730, 4224, 2183, 1683, 2207, 6306, 3242, 3757, 5295, 3770, 4795, 4796, 4799, 1727, 6851, 2244, 5318, 3799, 3295, 12000, 3296, 3311, 4341, 2305, 1793, 10000, 7442, 5395, 2328, 3367, 9000, 4395, 4396, 7471, 3895, 1847, 3896, 4925, 2366, 3905, 1356, 5968, 3418, 2395, 4447, 3947, 1902, 3951, 4976, 6000, 6519, 4984, 2427, 4995, 4996, 2462, 4000, 3495, 3496, 4012, 3501, 1967, 4535, 1465, 1488, 2011, 5596, 5595, 2529, 3562, 4595, 4596}
    max_hp_to_index = {value: idx for idx, value in enumerate(sorted(max_hp_values))}
    max_hp_from_index = {idx: value for value, idx in max_hp_to_index.items()}

    if way == 'to':
        if name == 'hero_configID' :
            return hero_configID_to_index.get(value,-1)
        if name == 'skill_configID':
            return skill_configID_to_index.get(value,-1)
        if name == 'buff_configID':
            return buff_configID_to_index.get(value,-1)
        if name == 'cooldown_max':
            return cooldown_max_to_index.get(value,-1)
        if name == 'max_hp':
            return max_hp_to_index.get(value,-1)
        
    if way == 'from':
        if name == 'hero_configID':
            return hero_configID_from_index.get(value,-1)
        if name == 'skill_configID':
            return skill_configID_from_index.get(value,-1)
        if name == 'buff_configID':
            return buff_configID_from_index.get(value,-1)
        if name == 'cooldown_max':
            return cooldown_max_from_index.get(value,-1)
        if name == 'max_hp':
            return max_hp_from_index.get(value,-1)
   
def proccess_rule(rule):
    available_rules = rule['available_rules']
    final_rule = rule['final_rule']
    tmp = {}
    tmp['fr'] = final_rule
    tmp['ar'] = available_rules
    return tmp
        
def proccess_hero_state(hero_state):

    tmpdict = OrderedDict()
    actor_state = hero_state['actor_state']
    slot_states = hero_state['skill_state']['slot_states']

    actor_state['config_id'] = hash('to',actor_state['config_id'], 'hero_configID')
    actor_state['max_hp'] = hash('to',actor_state['max_hp'], 'max_hp')

    camp = [int(actor_state['camp'][-1])]
    config_id = [actor_state['config_id']]
    runtime_id = [actor_state['runtime_id']]
    location = [actor_state['location']['x'], actor_state['location']['z']]
    hp = [actor_state['hp']]
    max_hp = [actor_state['max_hp']]
    behav_mode = [actor_state['behav_mode']]
    attack_target = [actor_state['attack_target']]

    
    level = [hero_state['level']]
    exp = [hero_state['exp']]
    money = [hero_state['money']]
    revive_time = [hero_state['revive_time']]
    killCnt = [hero_state['killCnt']]
    deadCnt = [hero_state['deadCnt']]
    assistCnt = [hero_state['assistCnt']]
    moneyCnt = [hero_state['moneyCnt']]
    totalHurt = [hero_state['totalHurt']]
    totalHurtToHero = [hero_state['totalHurtToHero']]
    totalBeHurtByHero = [hero_state['totalBeHurtByHero']]
    attack_range = [actor_state['attack_range']]


    basic_properties = level + attack_range + exp + money + revive_time + killCnt + deadCnt + assistCnt + moneyCnt + totalHurt + totalHurtToHero + totalBeHurtByHero

    value_names = ["monster_endurance", "organ_conti_attack", "phy_atk", "phy_def", "mgc_atk", "mgc_def", "mov_spd", "atk_spd", "ep", "max_ep", "hp_recover", "ep_recover", "phy_armor_hurt", 
                   "mgc_armor_hurt", "crit_rate", "crit_effe", "phy_vamp", "mgc_vamp", "cd_reduce", "ctrl_reduce"]
    values = [actor_state['values'][value_name] for value_name in value_names]

                         
    skills = []
    for slot_state in slot_states:
        skill_properties = ["configId", "slot_type", "level", "usable", "cooldown", "cooldown_max", "usedTimes", "hitHeroTimes", "succUsedInFrame", "nextConfigID", "comboEffectTime"]
        slot_state['configId'] = hash('to',slot_state['configId'], 'skill_configID')
        slot_state['nextConfigID'] = hash('to',slot_state['nextConfigID'], 'skill_configID')
        slot_state['cooldown_max'] = hash('to',slot_state['cooldown_max'], 'cooldown_max')
        slot_state['slot_type'] = int(slot_state['slot_type'][-1])
        slot_state['usable'] = 1 if slot_state['usable'] else 0
        skill = [slot_state[skill_property] for skill_property in skill_properties]
        # skill['slot_type'] = slot_state['slot_type']
        skills.append(skill)
    
    


    buffs = []
    if actor_state['buff_state'].get("buff_skills"):
        for buff_skill in actor_state['buff_state']['buff_skills']:
            # buff_properties = ["configId", "startTime", "times"]
            buff_properties = ["configId"]
            buff_skill['configId'] = hash('to', buff_skill['configId'], 'buff_configID')
            buff_skill['startTime'] = int(buff_skill['startTime'])
            buff_skill['times'] = int(buff_skill['times'])
            buff = [buff_skill[buff_property] for buff_property in buff_properties]
            buffs.append(buff[0])
    
    return camp + config_id + runtime_id + location + hp + max_hp + behav_mode + attack_target  + basic_properties + values + skills + buffs

def proccess_bullet_state(state_dict):
    runtime_id_list = []
    for hero_state in state_dict['frame_state']['hero_states']:
        config_id, runtime_id = getHeroId(hero_state)
        runtime_id_list.append(runtime_id[0])
    bullet_list = []
    if state_dict['frame_state'].get('bullets') == None:
        return bullet_list
    for bullet_state in state_dict['frame_state']['bullets']:
        source_actor = bullet_state['source_actor']
        if source_actor in runtime_id_list:
            bullet_state['camp'] = 0 if bullet_state['camp'] == 'PLAYERCAMP_MID' else int(bullet_state['camp'][-1])
            # bullet_state['slot_type'] = int(bullet_state['slot_type'][-1])
            bullet = [bullet_state['camp'], bullet_state['source_actor'],bullet_state['slot_type'], bullet_state['location']['x'], bullet_state['location']['z']]
            bullet_list.append(bullet)    
    return bullet_list

def proccess_npc_state(npc_states):
    npc_list = []
    for npc_state in npc_states:
        camp, type_id = None, None
        if npc_state['actor_type']=='ACTOR_ORGAN' and npc_state['sub_type'] == 'ACTOR_SUB_TOWER':
            if npc_state['camp'] == 'PLAYERCAMP_1'  or npc_state['camp'] == 'PLAYERCAMP_2':
                camp = [int(npc_state['camp'][-1])]
                type_id = [1] #1是防御塔
        if npc_state['actor_type']=='ACTOR_MONSTER' and npc_state['sub_type'] == 'ACTOR_SUB_SOLDIER':
            if npc_state['camp'] == 'PLAYERCAMP_1'  or npc_state['camp'] == 'PLAYERCAMP_2':
                camp = [int(npc_state['camp'][-1])]
                type_id = [2] #2是小兵
        if npc_state['actor_type']=='ACTOR_MONSTER' and npc_state['sub_type'] == 'ACTOR_SUB_NONE':
            if npc_state['camp'] == 'PLAYERCAMP_MID':
                camp = [0]
                type_id = [0] #3是野怪
        location = [npc_state['location']['x'], npc_state['location']['z']]
        runtime_id = [npc_state['runtime_id']]
        npc_state['max_hp'] = hash('to',npc_state['max_hp'], 'max_hp')
        hp = [npc_state['hp'], npc_state['max_hp']]
        if camp!=None and type_id!=None:
            # print(camp, type_id, location, hp)
            tmplist = camp + runtime_id + type_id + location + hp
            
            npc_list.append(tmplist)
    return npc_list

def proccess_cake_state(state_dict):
    cake_list = []
    if state_dict['frame_state'].get('cakes') == None:
        return cake_list
    for cake_state in state_dict['frame_state']['cakes']:
        location = [cake_state['collider']['location']['x'], cake_state['collider']['location']['z']]
        cake = location
        cake_list.append(cake)
    return cake_list


def add_infomation_into_state_dict(agent, state_dict, is_stochastic=True):
    """
    把当前帧的所有信息，进行处理，把概率，动作，奖励添加到state_dict中，并把dict中的numpy对象转换成数组
    
    :param index: 传入的对手索引, 0代表自己, 1代表对手
    :param frame_no: 当前是第几帧
    :param agent: 智能体的所有信息, 该智能体是训练/测试的智能体
    :param state_dict:  状态字典, 里面有很多环境相关的状态, 这里是对应index的字典
    :return: 转换后的对象
    """

    # 提取 act_data 中的 prob, value, action
    act_data = agent.act_data
    if is_stochastic:
        prob, value, action = act_data.prob, act_data.value, act_data.action
    else:
        prob, value, action = act_data.prob, act_data.value, act_data.d_action
    
    modified_state_dict = state_dict.copy()
    modified_state_dict['frame_no'] = state_dict['frame_state']['frameNo']
    modified_state_dict['net_prob'] = prob[0]
    modified_state_dict['net_value'] = value[0]
    modified_state_dict['net_action'] = action
    modified_state_dict['action'] = action

    modified_state_dict = convert_numpy_types(modified_state_dict)

    return modified_state_dict

# def proccess_state_dict_to_formatted_string(agent, state_dict):
#     # 处理英雄指令
#     state_dict = process_hero_commands(state_dict)
#     # 这里处理的是test的，也就是train时候的log
#     modified_state_dict = add_infomation_into_state_dict(agent, state_dict)
#     state_dict_to_formatted_str = transform_state_dict_to_formatted_string(modified_state_dict) 
#     return state_dict_to_formatted_str

# def transform_state_dict_to_formatted_string(state_dict):
#     # 如果 data 中包含 observation 字段，则进行分割处理
#     if 'observation' in state_dict and isinstance(state_dict['observation'], list):
#         # 使用划分模式对 observation 列表进行切分
#         state_dict['observation'] = split_observation_into_chunks(state_dict['observation'])
#     if 'legal_action' in state_dict and isinstance(state_dict['legal_action'], list):
#         # 使用划分模式对 observation 列表进行切分
#         state_dict['legal_action'] = split_legal_action_into_chunks(state_dict['legal_action'])
#     if 'sub_action_mask' in state_dict and isinstance(state_dict['sub_action_mask'], list):
#         # 使用划分模式对 observation 列表进行切分
#         state_dict['sub_action_mask'] = split_sub_action_mask_into_chunks(state_dict['sub_action_mask'])
#     if 'action' in state_dict and isinstance(state_dict['action'], list):
#         state_dict['action'] = add_annotation_to_action(state_dict['action'], state_dict['sub_action_mask'])
    
#     desired_order = [ 'my_hero_cmd','opponent_hero_cmd', 'action', 'legal_action', 'sub_action_mask', 'reward', 'value','prob','player_id','player_camp','game_id','frame_no','observation', 'frame_state']
#     ordered_dict = OrderedDict((key, state_dict[key]) for key in desired_order)
#     # state_dict = convert_numpy_types(state_dict)
#     formatted_content = format_json(ordered_dict)

#     return formatted_content

def compress_binary_list(lst):
    if not lst:
        return []
    
    compressed = []
    current_value = lst[0]
    count = 0
    
    for value in lst:
        if value == current_value:
            count += 1
        else:
            compressed.append(current_value)
            compressed.append(count)
            current_value = value
            count = 1
    # 列表结束时保存最后一段的值和计数
    compressed.append(current_value)
    compressed.append(count)
    
    return compressed

def decompress_binary_list(compressed):
    if not compressed or len(compressed) % 2 != 0:
        raise ValueError("压缩列表格式不正确")
    
    decompressed = []
    for i in range(0, len(compressed), 2):
        value = compressed[i]
        count = compressed[i + 1]
        decompressed.extend([value] * count)
    
    return decompressed

def encode_dict_into_BASE64(agent, state_dict, is_stochastic=False):
    """
    把帧信息，添加action，概率，等等进入，然后再转换成字符串
    
    :param agent: 智能体的所有信息, 该智能体是训练/测试的智能体
    :param state_dict:  状态字典, 里面有很多环境相关的状态, 这里是对应index的字典
    :param is_stochastic:  是否随机，这里是只有在评测exploit的时候会用到这个函数，所以默认为False，不随机，取d_action
    :return: 转换后的对象
    """
    modified_state_dict = add_infomation_into_state_dict(agent, state_dict, is_stochastic)
    # # modified_state_dict = filter_frame_infomation(state_dict)

    # proccessed_state_dict = filter_state_dict(modified_state_dict)

    # dump_to_str = json.dumps(proccessed_state_dict).replace(" ", "")

    # encoded_str = compress_to_base64(dump_to_str)


    encoded_str = analyze_action_to_concise_string(state_dict, modified_state_dict['net_prob'], modified_state_dict['legal_action'], modified_state_dict['action'][0], top_k=5)
    
    return encoded_str

import math

def calculate_hero_distance(observation, camp="PLAYERCAMP_1"):
    """
    计算两个英雄之间的距离
    
    Args:
        observation: 游戏状态观察数据
        camp: 主要阵营，默认为"PLAYERCAMP_1"
    
    Returns:
        float: 两英雄间的距离，如果英雄不在视野内返回116000.0
    """
    
    def get_transformed_coordinate(coordinate, transform_camp2_to_camp1):
        """转换坐标系"""
        if transform_camp2_to_camp1:
            return -coordinate
        return coordinate
    
    # 确定是否需要坐标转换
    transform_camp2_to_camp1 = (camp == "PLAYERCAMP_2")
    
    # 获取frame_state
    frame_state = observation['frame_state']
    
    # 分离英雄状态
    main_hero_state = None
    enemy_hero_state = None
    
    for hero in frame_state["hero_states"]:
        if hero["actor_state"]["camp"] == camp:
            main_hero_state = hero
        else:
            enemy_hero_state = hero
    
    # 如果找不到英雄状态，返回最大距离
    if not main_hero_state or not enemy_hero_state:
        return 116000.0
    
    # 获取主英雄位置
    main_actor_state = main_hero_state["actor_state"]
    main_loc_x_raw = main_actor_state['location'].get("x", 200000)
    main_loc_z_raw = main_actor_state['location'].get("z", 200000)
    main_loc_x = get_transformed_coordinate(main_loc_x_raw, transform_camp2_to_camp1)
    main_loc_z = get_transformed_coordinate(main_loc_z_raw, transform_camp2_to_camp1)
    
    # 获取敌方英雄位置
    enemy_actor_state = enemy_hero_state["actor_state"]
    enemy_loc_x_raw = enemy_actor_state['location'].get("x", 200000)
    enemy_loc_z_raw = enemy_actor_state['location'].get("z", 200000)
    enemy_loc_x = get_transformed_coordinate(enemy_loc_x_raw, transform_camp2_to_camp1)
    enemy_loc_z = get_transformed_coordinate(enemy_loc_z_raw, transform_camp2_to_camp1)
    
    # 检查是否有英雄在迷雾中（坐标>=100000表示不在视野内）
    if (enemy_loc_x_raw >= 100000 or enemy_loc_z_raw >= 100000 or 
        main_loc_x_raw >= 100000 or main_loc_z_raw >= 100000):
        return 116000.0  # 如果英雄不在视野内，返回最大距离
    
    # 计算欧几里得距离
    distance = math.sqrt((main_loc_x - enemy_loc_x)**2 + (main_loc_z - enemy_loc_z)**2)
    
    return distance


def save_frame_to_json(index, frame_no, agent, observation):
    """
    把帧信息，通过proccess_state_dict_to_formatted_string进行转换，然后再转保存成json格式，如果是第0帧，那么清空对应目录，否则就在原json格式中进行添加
    
    :param index: 传入的对手索引, 0代表自己, 1代表对手
    :param frame_no: 当前是第几帧
    :param agent: 智能体的所有信息, 该智能体是训练/测试的智能体
    :param state_dict:  状态字典, 里面有很多环境相关的状态, 这里是对应index的字典
    :return: 转换后的对象
    """
    if frame_no < GameConfig.JSON_FRAME_CNT:
        return
    # print(frame_no, GameConfig.JSON_FRAME_CNT)
    
    if GameConfig.JSON_FRAME_CNT == 0:
        initialize_directory(f'./frames/0')
        # initialize_directory(f'./frames/1')
    GameConfig.JSON_FRAME_CNT += 2
    # 指定 debug 文件夹路径和 JSON 文件名
    debug_dir = f'./frames/{index}'
    if not os.path.exists(debug_dir):
        os.makedirs(debug_dir)


    frd_hero_state = observation['frame_state']['hero_states'][index]
    actor_state = frd_hero_state['actor_state']
    frame_no = observation['frame_state']['frameNo']
    
    print(frame_no,f"{actor_state['hp']}/{actor_state['max_hp']}", actor_state['location'])
    # print(observation['combo_state'])
    observation_cpy = deepcopy(observation)
    observation_cpy = add_infomation_into_state_dict(agent, observation_cpy)

    observation_cpy['legal_action'] = split_legal_action_into_chunks(observation_cpy['legal_action'])
    observation_cpy['src_legal_action'] = split_legal_action_into_chunks(observation_cpy['src_legal_action'])

    observation_cpy['action'] = convert_numpy_types(observation_cpy['action'])
    observation_cpy['action'] = add_annotation_to_action(observation_cpy['action'], observation_cpy['sub_action_mask'])
    
    observation_cpy['sub_action_mask'] = split_sub_action_mask_into_chunks(observation_cpy['sub_action_mask'])

    hero_cmds = process_hero_commands(observation_cpy, compress=False)
    observation_cpy['my_hero_cmd'] = hero_cmds[0]
    observation_cpy['opponent_hero_cmd'] = hero_cmds[1]
    

    json_file = os.path.join(debug_dir, f"{frame_no}.json")
    formatted_content = format_json(observation_cpy)

    # 保存数据到 JSON 文件
    safe_save_to_json(formatted_content, json_file)




def split_legal_action_into_chunks(tmplist):
    """
    根据给定的模式, 将 observation 列表分割成多个子列表。
    """
    # observation   pattern = [102, 133, 102, 133, 14, 72, 72, 36, 36, 5, 20]
    pattern = [12, 16, 16, 16,16, 9,9,9,9, 9,9,9,9, 9,9,9,9]
    prenote = [
        '当前可执行动作: ',
        'movX',
        'movY',
        'skillX',
        'skillY',
        '发呆',
        '发呆',
        '若移动  可指定: ',
        '若平A:  可指定: ',
        '若1技能 可指定: ',
        '若2技能 可指定: ',
        '若3技能 可指定: ',
        '若治疗术 可指定:',
        '若闪现: 可指定: ',
        '若回城: 可指定: ',
        '若4技能 可指定: ',
        '若装备技能:可指定:', 
    ]
    note = [
        ["发呆", "发呆", "移动 ", "平A ", "1技能 ", "2技能 ", "3技能(大招) ", "治疗 ", "闪现 ", "回城 ", "4技能 ", "装备技能 "],
        ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", ""],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
        ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "],
    ]
    chunks = []
    index = 0
    pattern_index = 0
    
    while index < len(tmplist):
        # 依照当前模式的大小进行分割
        chunk_size = pattern[pattern_index % len(pattern)]
        tmpprenote = prenote[pattern_index % len(pattern)]
        tmpnote = note[pattern_index]
        slice = tmplist[index:index + chunk_size]
        slice_annotations = [f"{tmpnote[i]}" if int(value) == 1 else "" for i, value in enumerate(slice)]
        annotation_str = ''.join(slice_annotations)
        annotation_str = tmpprenote + annotation_str
        slice.append(annotation_str)
        chunks.append(slice)
        index += chunk_size
        pattern_index += 1
    return chunks

def add_annotation_to_action(actionlist, sub_action_mask_list):
    """
    为 action 添加注释。
    """
    a1 = ["发呆", "发呆", "移动 ", "平A ", "1技能 ", "2技能 ", "3技能(大招) ", "治疗 ", "闪现 ", "回城 ", "4技能 ", "装备技能 "]
    a2 = ["不指定 ","敌方英雄 ","自身 ","小兵1 ","小兵2 ","小兵3 ","小兵4 ","防御塔 ","野怪 "]

    
    tmplist = actionlist.copy()
    actionlist = []
    actionlist.append(tmplist)
    action,movX,movY,skillX,skillY,target = tmplist[0],tmplist[1],tmplist[2],tmplist[3],tmplist[4],tmplist[5]

        # 初始化要打印的字符串
    action_str = ""
    # 根据条件判断是否打印各个变量
    if sub_action_mask_list[action][0] == 1:
        action_str += f"即将执行={a1[action]}"
    if sub_action_mask_list[action][1] == 1:
        action_str += f", movx={movX}"
    if sub_action_mask_list[action][2] == 1:
        action_str += f", movy={movY}"
    if sub_action_mask_list[action][3] == 1:
        action_str += f", skillx={skillX}"
    if sub_action_mask_list[action][4] == 1:
        action_str += f", skilly={skillY}"
    if sub_action_mask_list[action][5] == 1:
        action_str += f", target={a2[target]}"
    actionlist.append([action_str])

    return actionlist
    
def split_sub_action_mask_into_chunks(tmplist):
    """
    根据给定的模式, 将 observation 列表分割成多个子列表。
    """
    prenote = [
        '没用 ',
        '没用 ',
        '若移动  action 6 维里面只有如下的有意义: ',
        '若平A:  action 6 维里面只有如下的有意义: ',
        '若1技能 action 6 维里面只有如下的有意义: ',
        '若2技能 action 6 维里面只有如下的有意义: ',
        '若3技能 action 6 维里面只有如下的有意义: ',
        '若治疗术 action 6 维里面只有如下的有意义: ',
        '若闪现: action 6 维里面只有如下的有意义: ',
        '若回城: action 6 维里面只有如下的有意义: ',
        '若4技能 action 6 维里面只有如下的有意义: ',
        '若装备技能:action 6 维里面只有如下的有意义: ', 
    ]
    note = [
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
        ["button ", "movX ", "movY ", "skillX ", "skillY ", "target "],
    ]
    chunks = []
    index = 0
    pattern_index = 0
    for pattern_index in range(12):
        # 依照当前模式的大小进行分割
        tmpprenote = prenote[pattern_index]
        tmpnote = note[pattern_index]
        slice = tmplist[pattern_index]
        slice_annotations = [f"{tmpnote[i]}" if int(value) == 1 else "" for i, value in enumerate(slice)]
        annotation_str = ''.join(slice_annotations)
        annotation_str = tmpprenote + annotation_str
        slice.append(annotation_str)
        chunks.append(slice)
    return chunks

import shutil
def clear_folder_and_create_log(folder_path):
    # 检查文件夹是否存在
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    # 删除文件夹中的所有内容
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)  # 删除文件或符号链接
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)  # 删除文件夹
        except Exception as e:
            print(f"删除文件 {file_path} 失败: {e}")

def format_json(obj, indent_level=0, max_elements_per_line_dict=10, max_elements_per_line_list=18*2):
    """
    Recursively format JSON objects according to specific rules:
    - Lists with only numbers are printed on one line if they are short.
    - If a list of numbers is too long, it is split into multiple lines without breaking numbers.
    - Dictionaries with only number values are printed on one line.
    - Other lists and dictionaries are formatted with indentation.
    """
    indent_space = '    '  # 4 spaces per indent level
    current_indent = indent_space * indent_level
    next_indent = indent_space * (indent_level + 1)

    def format_value(v):
        """
        Helper function to format values:
        - For floats, ensure exactly 3 decimal places, padded if necessary.
        """
        if isinstance(v, float):
            if v - int(v) == 0:
                return str(int(v))
            return "{:.3f}".format(v)
        else:
            return json.dumps(v, ensure_ascii=False)
        
    if isinstance(obj, dict):
        # 检查所有值是否为基本类型（数字、布尔、字符串）
        if all(isinstance(v, (int, float, bool, str)) for v in obj.values()):
            items = ', '.join(f'"{k}": {format_value(v)}' for k, v in obj.items())
            return '{' + items + '}'
        else:
            items = []
            for key, value in obj.items():
                formatted_value = format_json(value, indent_level + 1)
                items.append(f'\n{next_indent}"{key}": {formatted_value}')
            return '{' + ','.join(items) + f'\n{current_indent}}}'
            
    elif isinstance(obj, list):
        # 修复：明确区分数字列表和混合类型列表
        if all(isinstance(x, (int, float)) for x in obj):  # 只检查数字类型
            if len(obj) <= max_elements_per_line_list:
                elements = ', '.join(f'{format_value(x)}' for x in obj)
                return '[' + elements + ']'
            else:
                items = []
                for i in range(0, len(obj), max_elements_per_line_list):
                    chunk = obj[i:i + max_elements_per_line_list]
                    elements = ', '.join(f'{format_value(x)}' for x in chunk)
                    items.append(f'\n{next_indent}{elements}')
                return '[' + ','.join(items) + f'\n{current_indent}]'
        elif all(isinstance(x, (int, float, bool, str)) for x in obj):  # 基本类型但不全是数字
            if len(obj) <= max_elements_per_line_list:
                elements = ', '.join(f'{format_value(x)}' for x in obj)
                return '[' + elements + ']'
            else:
                items = []
                for i in range(0, len(obj), max_elements_per_line_list):
                    chunk = obj[i:i + max_elements_per_line_list]
                    elements = ', '.join(f'{format_value(x)}' for x in chunk)
                    items.append(f'\n{next_indent}{elements}')
                return '[' + ','.join(items) + f'\n{current_indent}]'
        else:
            # 包含复杂类型的列表，需要多行格式化
            items = []
            for item in obj:
                formatted_item = format_json(item, indent_level + 1)
                items.append(f'\n{next_indent}{formatted_item}')
            return '[' + ','.join(items) + f'\n{current_indent}]'
    else:
        return json.dumps(obj, ensure_ascii=False)
def compress_reward(reward_dict):
    """
    将reward字典压缩成一维列表
    顺序：hp_point, tower_hp_point, money, ep_rate, death, kill, exp, 
          last_hit_soldier, last_hit_crab, win, forward, multihead_reward, reward_sum
    """
    compressed = [
        reward_dict.get("hp_point", 0.0),
        reward_dict.get("tower_hp_point", 0.0),
        reward_dict.get("money", 0),
        reward_dict.get("ep_rate", 0.0),
        reward_dict.get("death", 0),
        reward_dict.get("kill", 0),
        reward_dict.get("exp", 0.0),
        reward_dict.get("last_hit_soldier", 0.0),
        reward_dict.get("last_hit_crab", 0.0),
        reward_dict.get("win", 0.0),
        reward_dict.get("forward", 0.0)
    ]
    
    # 添加multihead_reward列表
    multihead_reward = reward_dict.get("multihead_reward", [])
    compressed.extend(multihead_reward)
    
    # 添加reward_sum
    compressed.append(reward_dict.get("reward_sum", 0.0))
    
    return compressed

def filter_state_dict(state_dict):
    ordered_state_dict = OrderedDict()

    config_id, runtime_id = 0, 0
    for hero_state in state_dict['frame_state']['hero_states']:
        _, tmp = getHeroId(hero_state)
        if state_dict['player_id'] != tmp:
            config_id, runtime_id = getHeroId(hero_state)
    for feature in FILTER_FEATURE:
        if feature == 'frame_no':
            ordered_state_dict['frame_no'] = state_dict['frame_no']
        elif feature == 'reward':
            ordered_state_dict['reward'] = compress_reward(state_dict['reward'])
        elif feature == 'emy_id':
            ordered_state_dict['emy_id'] = [config_id, runtime_id]
        elif feature == 'legal_action':
            ordered_state_dict['legal_action'] = compress_binary_list(trans_float_to_int(state_dict['legal_action']))
        elif feature == 'src_legal_action':
            ordered_state_dict['src_legal_action'] = compress_binary_list(trans_float_to_int(state_dict['src_legal_action']))
        elif feature == 'sub_action_mask':
            sub_list = []
            for sub_action_mask_tmp in state_dict['sub_action_mask']:
                sub_list.extend(sub_action_mask_tmp)
            ordered_state_dict['sub_action_mask'] = compress_binary_list(trans_float_to_int(sub_list))
        elif feature == 'action':
            ordered_state_dict['action'] = state_dict['action']
        elif feature == 'hero_cmds':
            ordered_state_dict['hero_cmds'] = process_hero_commands(state_dict, compress=True)
        elif feature == 'my_hero' or feature == 'enemy_hero':
            my_player_id = state_dict['player_id']
            for hero_state in state_dict['frame_state']['hero_states']:
                if hero_state['player_id'] == my_player_id:
                    if 'my_hero' in FILTER_FEATURE:
                        ordered_state_dict['my_hero'] = proccess_hero_state(hero_state)
                else:
                    if 'enemy_hero' in FILTER_FEATURE:
                        ordered_state_dict['enemy_hero'] = proccess_hero_state(hero_state)
        elif feature == 'npcs':
            ordered_state_dict['npcs'] = proccess_npc_state(state_dict['frame_state']['npc_states'])
        elif feature == 'bullets':
            ordered_state_dict['bullets'] = proccess_bullet_state(state_dict)
        elif feature == 'cake':
            ordered_state_dict['cake'] = proccess_cake_state(state_dict)
        elif feature == 'net_prob':
            ordered_state_dict['net_prob'] = [round(x, 3) for x in state_dict['net_prob']]
        elif feature == 'rule':
            ordered_state_dict['rule'] = proccess_rule(state_dict['rule'])
        elif feature == 'combo_state':
            ordered_state_dict['combo_state'] = state_dict['combo_state']

    return ordered_state_dict


def get_rule_name_by_id(rule_id):
    rules = RULES.rules
    for rule in rules:
        if rule['rule_id'] == rule_id:
            return rule['rule_name']
    return f"找不到id={rule_id}的规则"


def reconstruct_rule(rule):
    # rule = state_dict['rule']
    available_rules = rule['ar']
    final_rule = rule['fr']
    tmp = {}
    tmp['final_rule'] = get_rule_name_by_id(final_rule)
    tmp['available_rules'] = [get_rule_name_by_id(id) for id in available_rules]
    return tmp


def reconstruct_hero_state(hero_list):
    idx = 0
    # 提取固定部分
    camp = hero_list[idx]; idx += 1
    config_id = hero_list[idx]; idx += 1
    runtime_id = hero_list[idx]; idx += 1
    location_x = hero_list[idx]; idx += 1
    location_z = hero_list[idx]; idx += 1
    hp = hero_list[idx]; idx += 1
    max_hp = hero_list[idx]; idx += 1
    behav_mode = hero_list[idx]; idx += 1
    attack_target = hero_list[idx]; idx += 1
    # basic_properties = level + attack_range + exp + money + revive_time + killCnt + deadCnt + assistCnt + moneyCnt + totalHurt + totalHurtToHero + totalBeHurtByHero
    level = hero_list[idx]; idx += 1
    attack_range = hero_list[idx]; idx += 1    
    exp = hero_list[idx]; idx += 1
    money = hero_list[idx]; idx += 1
    revive_time = hero_list[idx]; idx += 1
    killCnt = hero_list[idx]; idx += 1
    deadCnt = hero_list[idx]; idx += 1
    assistCnt = hero_list[idx]; idx += 1
    moneyCnt = hero_list[idx]; idx += 1
    totalHurt = hero_list[idx]; idx += 1
    totalHurtToHero = hero_list[idx]; idx += 1
    totalBeHurtByHero = hero_list[idx]; idx += 1

    max_hp = hash('from',max_hp, 'max_hp')
    config_id = hash('from',config_id, 'hero_configID')
    # 提取values
    value_names = ["monster_endurance", "organ_conti_attack", "phy_atk", "phy_def", "mgc_atk", "mgc_def", "mov_spd", "atk_spd", "ep", "max_ep",
                   "hp_recover", "ep_recover", "phy_armor_hurt", "mgc_armor_hurt", "crit_rate", "crit_effe",
                   "phy_vamp", "mgc_vamp", "cd_reduce", "ctrl_reduce"]
    values = {}
    for value_name in value_names:
        values[value_name] = hero_list[idx]
        idx += 1

    # 提取技能和buff
    skills = []
    buffs = []
    while idx < len(hero_list):
        item = hero_list[idx]
        idx += 1
        if isinstance(item, list):
            if len(item) == 11:
                # 是一个技能
                skills.append(item)
        else:  # 是一个buff
            item = hash('from',item, 'buff_configID')
            buffs.append([item])

    concat_str = f""
    if camp == 1:
        concat_str += '蓝方'
    elif camp == 2:
        concat_str += '红方'
    if config_id == 133:
        concat_str += '狄仁杰'
    elif config_id == 199:
        concat_str += '公孙离'
    elif config_id == 508:
        concat_str += '伽罗'
    # 重建actor_state
    actor_state = {
        'nick_name': concat_str,
        'camp': camp,
        'config_id': config_id,
        'runtime_id': runtime_id,
        'location': {'x': location_x, 'z': location_z},
        'hp': hp,
        'max_hp': max_hp,
        'behav_mode': behav_mode,
        'attack_target': attack_target, 
        'basic_properties': {
            
            'level': level,
            'attack_range': attack_range,
            'totalHurt': totalHurt,
            'totalHurtToHero': totalHurtToHero,
            'totalBeHurtByHero': totalBeHurtByHero,
            'exp': exp,
            'money': money,
            'revive_time': revive_time,
            'killCnt': killCnt,
            'deadCnt': deadCnt,
            'assistCnt': assistCnt,
            'moneyCnt': moneyCnt
        },
        'values': values,
        'buff_skills': []
    }

    # 重建技能状态
    skill_properties = ["configId", "slot_type", "level", "usable", "cooldown", "cooldown_max", "usedTimes",
                        "hitHeroTimes", "succUsedInFrame", "nextConfigID", "comboEffectTime"]
    slot_states = []
    for skill in skills:
        slot_state = {}
        for i, prop in enumerate(skill_properties):
            if prop == 'configId' or prop == 'nextConfigID':
                skill[i] = hash('from',skill[i], 'skill_configID')
            if prop == 'cooldown_max':
                skill[i] = hash('from',skill[i], 'cooldown_max')
            slot_state[prop] = skill[i]
        slot_states.append(slot_state)
    skill_state = {'slot_states': slot_states}

    # 重建buff状态
    if buffs:
        # buff_properties = ["configId", "startTime", "times"]
        buff_properties = ["configId"]
        buff_skills = []
        for buff in buffs:
            buff_skill = {}
            for i, prop in enumerate(buff_properties):
                buff_skill[prop] = buff[i]
            buff_skills.append(buff_skill)
        actor_state['buff_skills'] = buff_skills

    # 组合hero_state
    hero_state = {
        'actor_state': actor_state,
        'skill_state': skill_state
    }
    return hero_state

def reconstruct_bullet_state(decoded_dict):
    bullet_list = decoded_dict['bullets']
    my_hero_camp = decoded_dict['my_hero']['actor_state']['camp']
    my_hero_config_id = decoded_dict['my_hero']['actor_state']['config_id']
    enemy_hero_config_id = decoded_dict['emy_id'][0]
    my_hero_runtime_id = decoded_dict['my_hero']['actor_state']['runtime_id']
    enemy_hero_runtime_id = decoded_dict['emy_id'][1]

    bullets = []
    d = {'蓝方':{},'红方':{}}
    
    bullet_list = sorted(bullet_list, key=lambda bullet: bullet[2])

    for bullet in bullet_list:
        camp = bullet[0]
        camp_str = '蓝方' if camp == 1 else '红方'
        source_actor = bullet[1]
        
        my_hero_name = '狄仁杰' if my_hero_config_id == 133 else '公孙离' if my_hero_config_id == 199 else '伽罗'
        enemy_hero_name = '狄仁杰' if enemy_hero_config_id == 133 else '公孙离' if enemy_hero_config_id == 199 else '伽罗'

        source_actor_str = '我方' if source_actor == my_hero_runtime_id else '敌方'
        source_actor_str += my_hero_name if source_actor == my_hero_runtime_id else enemy_hero_name


        slot_type = bullet[2]
        location_x = bullet[3] 
        location_z = bullet[4]

        slot_type = '平A' if slot_type == 0 else '1技能' if slot_type == 1 else '2技能' if slot_type == 2 else '3技能' if slot_type == 3 else '治疗' if slot_type == 4 else '闪现' if slot_type == 5 else '未知'

        if source_actor_str not in d[camp_str]:
            d[camp_str][source_actor_str] = {}
        if slot_type not in d[camp_str][source_actor_str]:
            d[camp_str][source_actor_str][slot_type] = []
        d[camp_str][source_actor_str][slot_type].append((location_x, location_z))
    
    # bullet_state = {
    #     'nick_name': f"{camp}方{source_actor}号英雄的{slot_type}技能",
    #     'camp': camp,
    #     'source_actor': source_actor,
    #     'slot_type': slot_type,
    #     'location': {'x': location_x, 'z': location_z}
    # }
    # bullets.append(bullet_state)
    return d

def reconstruct_npc_state(decoded_dict):
    npc_list = decoded_dict['npcs']
    my_hero_camp = decoded_dict['my_hero']['actor_state']['camp']
    npcs = []
    sorted_npc_list = sorted(npc_list, key=lambda npc: npc[0])
    sorted_npc_list = sorted(npc_list, key=lambda npc: npc[1])
    camp_1_soldier_runtime_id = 0
    camp_2_soldier_runtime_id = 0

    blue = "蓝方"
    red = "红方"
    if my_hero_camp == 1:
        blue += "(我方)"
    else:
        red += "(我方)"

    d = {blue:[],red:[],'中立':[]}
    for npc in sorted_npc_list:
        camp = npc[0]
        runtime_id = npc[1]
        type_id = npc[2]
        location_x = npc[3]
        location_z = npc[4]
        hp = npc[5]
        max_hp = npc[6]

        max_hp = hash('from', max_hp, 'max_hp')



        concat_str = f""
        # 重建camp字符串
        if camp == 1:
            camp_str = 'PLAYERCAMP_1'
            concat_str += blue + '-'
        elif camp == 2:
            camp_str = 'PLAYERCAMP_2'
            concat_str += red + '-'
        elif camp == 0:
            camp_str = 'PLAYERCAMP_MID'
            concat_str += '中立'
        else:
            camp_str = 'UNKNOWN'

        # 重建actor_type和sub_type
        if type_id == 1:
            actor_type = 'ACTOR_ORGAN'
            sub_type = 'ACTOR_SUB_TOWER'
            concat_str += '防御塔'
        elif type_id == 2:
            actor_type = 'ACTOR_MONSTER'
            sub_type = 'ACTOR_SUB_SOLDIER'
            if camp == 1:
                camp_1_soldier_runtime_id += 1
                concat_str += f'小兵{camp_1_soldier_runtime_id}'
            elif camp == 2:
                camp_2_soldier_runtime_id += 1
                concat_str += f'小兵{camp_2_soldier_runtime_id}'

        elif type_id == 0:
            actor_type = 'ACTOR_MONSTER'
            sub_type = 'ACTOR_SUB_NONE'
            concat_str += '河道蟹'
        else:
            actor_type = 'UNKNOWN'
            sub_type = 'UNKNOWN'

        
         
        npc_state = {
            'runtime_id': runtime_id,
            'nick_name': concat_str,
            # 'actor_type': actor_type,
            # 'sub_type': sub_type,
            # 'camp': camp_str,
            'location': {'x': location_x, 'z': location_z},
            'hp/max_hp': f"{hp} / {max_hp}"
        }
        if camp == 1:
            d[blue].append(npc_state)
        elif camp == 2:
            d[red].append(npc_state)
        elif camp == 0:
            d['中立'].append(npc_state)
        # npcs.append(npc_state)
    return d

def reconstruct_cake_state(cake_list):
    cakes = []
    for cake in cake_list:
        location_x = cake[0]
        location_z = cake[1]
        cake_state = {
            'location': {'x': location_x, 'z': location_z}
        }
        cakes.append(cake_state)
    return cakes

def decompress_reward(compressed_list):
    """
    将一维列表还原成reward字典
    """
    if len(compressed_list) < 12:  # 至少需要11个基础字段 + reward_sum
        raise ValueError("压缩列表长度不足")
    
    # 基础字段（前11个）
    reward_dict = {
        "hp_point": compressed_list[0],
        "tower_hp_point": compressed_list[1], 
        "money": int(compressed_list[2]),  # money应该是整数
        "ep_rate": compressed_list[3],
        "death": int(compressed_list[4]),  # death应该是整数
        "kill": int(compressed_list[5]),   # kill应该是整数
        "exp": compressed_list[6],
        "last_hit_soldier": compressed_list[7],
        "last_hit_crab": compressed_list[8],
        "win": compressed_list[9],
        "forward": compressed_list[10]
    }
    
    # multihead_reward（倒数第二个到第11个之间的所有元素）
    multihead_reward = compressed_list[11:-1]
    reward_dict["multihead_reward"] = multihead_reward
    
    # reward_sum（最后一个元素）
    reward_dict["reward_sum"] = compressed_list[-1]
    
    return reward_dict
def find_continuous_block(mask_array):
    """
    在一个掩码数组中找到连续为1的区块，并返回其[起始, 结束]索引。
    假定只有一个连续区块。
    """
    indices = np.where(mask_array == 1)[0]
    if len(indices) == 0:
        return None  # 没有找到合法区间
    
    # 区间的开始是第一个1的索引，结束是最后一个1的索引
    return [indices[0], indices[-1]]

def analyze_action_to_concise_string(state_dict, prob_85_dim, legal_action_flat, chosen_action_idx, top_k=3):
    """
    根据模型输出和最终执行的动作，生成一个精简的、两行的分析字符串。
    方向偏移会以连续区间的形式展示。

    Args:
        prob_85_dim (np.ndarray or list): 85维的概率数组。
        legal_action_flat (np.ndarray or list): 展平后的一维合法动作数组 (长度184)。
        chosen_action_idx (int): 最终实际选择的按钮动作的索引 (0-11)。
        top_k (int): 在生成摘要时，每个类别取前k个最可能的选项。

    Returns:
        str: 精简的、两行的分析报告。
    """
    dist = calculate_hero_distance(state_dict)

    # --- 1. 数据准备和解析 ---
    if not isinstance(prob_85_dim, np.ndarray):
        prob_85_dim = np.array(prob_85_dim)
    if not isinstance(legal_action_flat, np.ndarray):
        legal_action_flat = np.array(legal_action_flat)

    # 定义名称
    button_actions = ["发呆", "发呆", "移动", "平A", "1技能", "2技能", "3技能", 
                      "治疗", "闪现", "回城", "4技能", "装备技能"]
    target_names = ["不指定", "敌方英雄", "自身", "小兵1", "小兵2", 
                    "小兵3", "小兵4", "防御塔", "野怪"]

    # 解析概率分布
    button_probs = prob_85_dim[0:12]
    target_probs = prob_85_dim[76:85]

    # 解析展平的合法动作
    legal_buttons = legal_action_flat[0:12]
    legal_mov_x, legal_mov_z = legal_action_flat[12:28], legal_action_flat[28:44]
    legal_skill_x, legal_skill_z = legal_action_flat[44:60], legal_action_flat[60:76]
    conditional_target_masks = legal_action_flat[76:184].reshape(12, 9)

    # --- 2. 生成第一行：Top K 动作概率总览 ---
    legal_button_indices = np.where(legal_buttons == 1)[0]
    legal_button_info = sorted(
        [(button_probs[i], button_actions[i]) for i in legal_button_indices],
        reverse=True
    )
    
    line1_parts = [f"{name} 【{prob:.0%}】" for prob, name in legal_button_info[:top_k]]
    line1 = " ".join(line1_parts)

    # --- 3. 生成第二行：分析指定的 chosen_action_idx ---
    action_name = button_actions[chosen_action_idx]
    line2_parts = [f"按下{action_name}，"]

    # 3a. 目标分析
    specific_target_mask = conditional_target_masks[chosen_action_idx]
    legal_target_indices = np.where(specific_target_mask == 1)[0]
    
    if len(legal_target_indices) > 0:
        legal_target_info = sorted(
            [(target_probs[i], target_names[i]) for i in legal_target_indices],
            reverse=True
        )
        target_summary = " ".join([f"{name} 【{prob:.0%}】" for prob, name in legal_target_info[:top_k]])
        line2_parts.append(f"目标：{target_summary}，")

    # 3b. 偏移/方向分析 (使用新的区间查找逻辑)
    action_needs_direction = False
    if chosen_action_idx == 2:
        legal_x, legal_z = legal_mov_x, legal_mov_z
        action_needs_direction = True
    elif chosen_action_idx in [4, 5, 6, 10, 11]:
        legal_x, legal_z = legal_skill_x, legal_skill_z
        action_needs_direction = True

    if action_needs_direction:
        x_range = find_continuous_block(legal_x)
        z_range = find_continuous_block(legal_z)
        
        range_strings = []
        if x_range:
            range_strings.append(f"{x_range}")
        if z_range:
            range_strings.append(f"{z_range}")
        
        if range_strings:
            line2_parts.append(",".join(range_strings))

    line2 = " ".join(line2_parts).strip().strip("，")

    return f"距离{dist}; {line1}\n{line2}"


def analyze_prob_distribution_to_string(prob_85_dim, top_n=5):
    """
    分析85维概率分布，返回格式化的字符串结果
    
    Args:
        prob_85_dim: 85维的概率数组
        top_n: 显示前N个最高概率的选项
    
    Returns:
        str: 包含完整分析结果的字符串
    """
    
    # 确保输入是numpy数组
    if not isinstance(prob_85_dim, np.ndarray):
        prob_85_dim = np.array(prob_85_dim)
    
    # 定义分割点 [12, 16, 16, 16, 16, 9]
    label_sizes = [12, 16, 16, 16, 16, 9]
    split_points = np.cumsum([0] + label_sizes)
    
    # 分割概率数组
    button_probs = prob_85_dim[split_points[0]:split_points[1]]      # 0-11: Button动作
    move_x_probs = prob_85_dim[split_points[1]:split_points[2]]      # 12-27: 移动X方向
    move_z_probs = prob_85_dim[split_points[2]:split_points[3]]      # 28-43: 移动Z方向  
    skill_x_probs = prob_85_dim[split_points[3]:split_points[4]]     # 44-59: 技能X方向
    skill_z_probs = prob_85_dim[split_points[4]:split_points[5]]     # 60-75: 技能Z方向
    target_probs = prob_85_dim[split_points[5]:split_points[6]]      # 76-84: 目标选择
    
    # 构建结果字符串
    result_lines = []
    
    result_lines.append("=" * 80)
    result_lines.append("                    智能体动作概率分析报告")
    result_lines.append("=" * 80)
    
    # 1. 分析Button动作概率（降序）
    button_actions = ["发呆", "发呆", "移动", "平A", "1技能", "2技能", "3技能(大招)", 
                     "治疗", "闪现", "回城", "4技能", "装备技能"]
    
    result_lines.append(f"\n🎮 【Button动作概率分析】（前{top_n}项）")
    result_lines.append("-" * 50)
    button_sorted_idx = np.argsort(button_probs)[::-1]
    for i in range(min(top_n, len(button_probs))):
        idx = button_sorted_idx[i]
        prob = button_probs[idx]
        action = button_actions[idx]
        result_lines.append(f"  {i+1}. {action:<12} : {prob:.4f} ({prob*100:.2f}%)")
    
    # 2. 分析移动方向概率
    result_lines.append(f"\n🏃 【移动方向概率分析】")
    result_lines.append("-" * 50)
    move_direction, move_lines = analyze_direction_probs_to_string(move_x_probs, move_z_probs, "移动", top_n)
    result_lines.extend(move_lines)
    result_lines.append(f"  🧭 最可能的移动方向: {move_direction}")
    
    # 3. 分析技能释放方向概率  
    result_lines.append(f"\n⚡【技能释放方向概率分析】")
    result_lines.append("-" * 50)
    skill_direction, skill_lines = analyze_direction_probs_to_string(skill_x_probs, skill_z_probs, "技能释放", top_n)
    result_lines.extend(skill_lines)
    result_lines.append(f"  🎯 最可能的技能释放方向: {skill_direction}")
    
    # 4. 分析目标选择概率（降序）
    target_names = ["不指定", "敌方英雄", "自身", "小兵1", "小兵2", 
                   "小兵3", "小兵4", "防御塔", "野怪"]
    
    result_lines.append(f"\n🎯 【目标选择概率分析】（前{top_n}项）")
    result_lines.append("-" * 50)
    target_sorted_idx = np.argsort(target_probs)[::-1]
    for i in range(min(top_n, len(target_probs))):
        idx = target_sorted_idx[i] 
        prob = target_probs[idx]
        target = target_names[idx]
        result_lines.append(f"  {i+1}. {target:<8} : {prob:.4f} ({prob*100:.2f}%)")
    
    # 5. 总体策略分析
    result_lines.append(f"\n📊 【总体策略分析】")
    result_lines.append("-" * 50)
    
    # 获取最可能的动作
    top_button_idx = button_sorted_idx[0]
    top_button_action = button_actions[top_button_idx]
    top_button_prob = button_probs[top_button_idx]
    
    top_target_idx = target_sorted_idx[0]
    top_target = target_names[top_target_idx]
    top_target_prob = target_probs[top_target_idx]
    
    result_lines.append(f"  最可能执行的动作: {top_button_action} (概率: {top_button_prob:.4f})")
    result_lines.append(f"  最可能选择的目标: {top_target} (概率: {top_target_prob:.4f})")
    
    # 战斗倾向分析
    combat_actions = [3, 4, 5, 6, 10, 11]  # 平A, 1技能, 2技能, 3技能, 4技能, 装备技能
    combat_prob = np.sum(button_probs[combat_actions])
    move_prob = button_probs[2]
    defensive_actions = [7, 8, 9]  # 治疗, 闪现, 回城
    defensive_prob = np.sum(button_probs[defensive_actions])
    
    result_lines.append(f"  战斗倾向概率: {combat_prob:.4f} ({combat_prob*100:.2f}%)")
    result_lines.append(f"  移动倾向概率: {move_prob:.4f} ({move_prob*100:.2f}%)")
    result_lines.append(f"  防御倾向概率: {defensive_prob:.4f} ({defensive_prob*100:.2f}%)")
    
    if combat_prob > move_prob and combat_prob > defensive_prob:
        result_lines.append(f"  🔥 当前策略倾向: 【攻击型】")
    elif move_prob > defensive_prob:
        result_lines.append(f"  🏃 当前策略倾向: 【机动型】") 
    else:
        result_lines.append(f"  🛡️ 当前策略倾向: 【防御型】")
        
    result_lines.append("=" * 80)
    
    # 将所有行连接为一个字符串
    return "\n".join(result_lines)


def analyze_direction_probs_to_string(x_probs, z_probs, action_type, top_n=3):
    """
    分析方向概率，返回方向名称和详细信息行列表
    
    Args:
        x_probs: X轴方向概率(16维)
        z_probs: Z轴方向概率(16维) 
        action_type: 动作类型("移动"或"技能释放")
        top_n: 显示前N个最高概率的方向
    
    Returns:
        tuple: (best_direction, result_lines)
    """
    
    result_lines = []
    
    # 计算期望方向向量
    x_indices = np.arange(16)
    z_indices = np.arange(16)
    
    # 将索引转换为角度 (0-15 对应 0-2π)
    x_angles = x_indices * 2 * np.pi / 16
    z_angles = z_indices * 2 * np.pi / 16
    
    # 计算期望的X和Z方向
    exp_x = np.sum(np.cos(x_angles) * x_probs)
    exp_z = np.sum(np.sin(z_angles) * z_probs)
    
    # 将期望向量转换为方位词
    angle = np.arctan2(exp_z, exp_x)
    angle_degrees = np.degrees(angle) % 360
    
    # 定义8个主要方位
    directions = [
        (0, "正东"), (45, "东北"), (90, "正北"), (135, "西北"),
        (180, "正西"), (225, "西南"), (270, "正南"), (315, "东南")
    ]
    
    # 找到最接近的方位
    min_diff = float('inf')
    best_direction = "正东"
    
    for dir_angle, dir_name in directions:
        diff = min(abs(angle_degrees - dir_angle), 360 - abs(angle_degrees - dir_angle))
        if diff < min_diff:
            min_diff = diff
            best_direction = dir_name
    
    # 显示详细的方向分布
    result_lines.append(f"  📍 {action_type}方向向量: X轴期望={exp_x:.3f}, Z轴期望={exp_z:.3f}")
    result_lines.append(f"  🧭 主要{action_type}方向角度: {angle_degrees:.1f}°")
    
    # 显示前N个最高概率的离散方向
    x_top_idx = np.argsort(x_probs)[::-1][:top_n]
    z_top_idx = np.argsort(z_probs)[::-1][:top_n]
    
    result_lines.append(f"  ➡️  X轴前{top_n}高概率{action_type}方向:")
    for i, idx in enumerate(x_top_idx):
        angle_deg = (idx * 360 / 16) % 360
        direction_name = get_direction_name(angle_deg)
        result_lines.append(f"      {i+1}. 方向{idx:2d} ({angle_deg:3.0f}° - {direction_name}) : {x_probs[idx]:.4f} ({x_probs[idx]*100:.2f}%)")
    
    result_lines.append(f"  ⬆️  Z轴前{top_n}高概率{action_type}方向:")
    for i, idx in enumerate(z_top_idx):
        angle_deg = (idx * 360 / 16) % 360
        direction_name = get_direction_name(angle_deg)
        result_lines.append(f"      {i+1}. 方向{idx:2d} ({angle_deg:3.0f}° - {direction_name}) : {z_probs[idx]:.4f} ({z_probs[idx]*100:.2f}%)")
    
    # 计算合成方向强度
    direction_intensity = np.sqrt(exp_x**2 + exp_z**2)
    result_lines.append(f"  💪 {action_type}方向确定性: {direction_intensity:.3f} (越大越确定)")
    
    return best_direction, result_lines

def get_direction_name(angle_degrees):
    """根据角度返回方位名称"""
    directions = [
        (0, "正东"), (45, "东北"), (90, "正北"), (135, "西北"),
        (180, "正西"), (225, "西南"), (270, "正南"), (315, "东南")
    ]
    
    min_diff = float('inf')
    best_direction = "正东"
    
    for dir_angle, dir_name in directions:
        diff = min(abs(angle_degrees - dir_angle), 360 - abs(angle_degrees - dir_angle))
        if diff < min_diff:
            min_diff = diff
            best_direction = dir_name
    
    return best_direction

# 保持原有的打印函数，但现在它调用字符串版本
def analyze_prob_distribution(prob_85_dim, top_n=5):
    """
    分析85维概率分布，直接打印结果
    """
    result_string = analyze_prob_distribution_to_string(prob_85_dim, top_n)
    print(result_string)

def decode_BASE64_into_dict(encoded_str):
    decoded_str = decompress_from_base64(encoded_str)
    decoded_dict = json.loads(decoded_str)

    for feature in FILTER_FEATURE:
        if feature == 'legal_action' and 'legal_action' in decoded_dict:
            decoded_dict['legal_action'] = decompress_binary_list(decoded_dict['legal_action'])
            decoded_dict['legal_action'] = split_legal_action_into_chunks(decoded_dict['legal_action'])
        
        elif feature == 'emy_id' and 'emy_id' in decoded_dict:
            decoded_dict['emy_id'] == feature
        
        elif feature == 'src_legal_action' and 'src_legal_action' in decoded_dict:
            decoded_dict['src_legal_action'] = decompress_binary_list(decoded_dict['src_legal_action'])
            decoded_dict['src_legal_action'] = split_legal_action_into_chunks(decoded_dict['src_legal_action'])
        
        elif feature == 'sub_action_mask' and 'sub_action_mask' in decoded_dict:
            decoded_dict['sub_action_mask'] = decompress_binary_list(decoded_dict['sub_action_mask'])
            decoded_dict['sub_action_mask'] = [decoded_dict['sub_action_mask'][i:i+6] for i in range(0, len(decoded_dict['sub_action_mask']), 6)]
            decoded_dict['sub_action_mask'] = split_sub_action_mask_into_chunks(decoded_dict['sub_action_mask'])
        
        elif feature in ['my_hero_cmd', 'opponent_hero_cmd'] and 'hero_cmds' in decoded_dict:
            my_hero_cmds, opponent_hero_cmds = decompress_hero_commands(decoded_dict['hero_cmds'])
            if 'my_hero_cmd' in FILTER_FEATURE:
                decoded_dict['my_hero_cmd'] = my_hero_cmds
            if 'opponent_hero_cmd' in FILTER_FEATURE:
                decoded_dict['opponent_hero_cmd'] = opponent_hero_cmds
        elif feature == 'reward' and 'reward' in decoded_dict:
            decoded_dict['reward'] = decompress_reward(decoded_dict['reward'])

        
        elif feature == 'my_hero' and 'my_hero' in decoded_dict:
            decoded_dict['my_hero'] = reconstruct_hero_state(decoded_dict['my_hero'])
        
        elif feature == 'enemy_hero' and 'enemy_hero' in decoded_dict:
            decoded_dict['enemy_hero'] = reconstruct_hero_state(decoded_dict['enemy_hero'])
        
        elif feature == 'npcs' and 'npcs' in decoded_dict:
            decoded_dict['npcs'] = reconstruct_npc_state(decoded_dict)
        
        elif feature == 'bullets' and 'bullets' in decoded_dict:
            decoded_dict['bullets'] = reconstruct_bullet_state(decoded_dict)
        
        elif feature == 'cake' and 'cake' in decoded_dict:
            decoded_dict['cake'] = reconstruct_cake_state(decoded_dict['cake'])

        elif feature == 'rule' and 'rule' in decoded_dict:
            decoded_dict['rule'] = reconstruct_rule(decoded_dict['rule'])
        
        elif feature == 'combo_state' and 'combo_state' in decoded_dict:
            decoded_dict['combo_state'] = decoded_dict['combo_state']

        elif feature == 'net_prob' and 'net_prob' in decoded_dict:
            decoded_dict['net_prob'] = analyze_prob_distribution_to_string(decoded_dict['net_prob'], top_n=5)


    # 处理action（需要在sub_action_mask处理之后）
        elif feature == 'action' and 'action' in decoded_dict:
            decoded_dict['action'] = add_annotation_to_action(decoded_dict['action'], decoded_dict['sub_action_mask'])

    return decoded_dict

