"""两个钢框架模型共用的 OpenSeesPy 建模和分析函数。

本模块把原型模型中重复使用的节点、截面、单元、重力分析、
模态分析和动力分析设置集中在一起，供普通 MRF 与可更换耗能角钢 MRF
共同调用。几何和材料参数均采用 mm、N、s 单位体系。
"""

import csv
import math
from pathlib import Path

import openseespy.opensees as ops

from ..config import MaterialConfig, default_material_config


X_COORDS = [-9000.0, -7500.0, 0.0, 7500.0, 9000.0]
Y_COORDS = [0.0, 5000.0, 9000.0, 13000.0, 17000.0, 21000.0, 25000.0]
P_LOADS = [28126.0, 168756.0, 281260.0, 168756.0, 28126.0]

G = 9800.0
FY = default_material_config().main_frame_yield_strength_mpa
ES = default_material_config().elastic_modulus_mpa
STEEL_B = 0.01
NP_INTEGRATION = 5

MAT_ID_STEEL = 11
COL_SEC_TAGS = [None, 11, 12, 13, 14, 15, 16]
BEAM_SEC_TAGS = [None, 21, 22, 23, 24, 25, 26]
COL_INT_TAGS = [None, 111, 112, 113, 114, 115, 116]
BEAM_INT_TAGS = [None, 121, 122, 123, 124, 125, 126]

COL_TRANSF_TAG = 1
BEAM_TRANSF_TAG = 2


def ensure_directory(path: Path) -> Path:
    """确保目录存在并返回该路径。"""

    path.mkdir(parents=True, exist_ok=True)
    return path


def create_frame_nodes_and_constraints() -> None:
    """建立框架节点、底部约束和楼层水平刚性约束。"""

    for story_idx, y in enumerate(Y_COORDS):
        for col_idx, x in enumerate(X_COORDS, start=1):
            node_tag = story_idx * 100 + col_idx
            ops.node(node_tag, x, y)

    for node_tag in range(1, 6):
        ops.fix(node_tag, 1, 1, 1)

    for story in range(1, 7):
        master_node = story * 100 + 3
        for col in range(1, 6):
            if col == 3:
                continue
            slave_node = story * 100 + col
            ops.equalDOF(master_node, slave_node, 1)


def define_w_section(sec_id: int, mat_id: int, d: float, bf: float, tf: float, tw: float,
                     nfdw: int, nftw: int, nfbf: int, nftf: int) -> None:
    """用纤维截面定义 H/W 型钢截面。

    参数均为截面几何尺寸和纤维划分数量，坐标按 OpenSees 纤维截面
    的局部 ``y-z`` 平面给出。
    """

    dw = d - 2.0 * tf
    y1 = -d / 2.0
    y2 = -dw / 2.0
    y3 = dw / 2.0
    y4 = d / 2.0
    z1 = -bf / 2.0
    z2 = -tw / 2.0
    z3 = tw / 2.0
    z4 = bf / 2.0

    ops.section("Fiber", sec_id)
    ops.patch("rect", mat_id, nftf, nfbf, y1, z1, y2, z4)
    ops.patch("rect", mat_id, nfdw, nftw, y2, z2, y3, z3)
    ops.patch("rect", mat_id, nftf, nfbf, y3, z1, y4, z4)


def define_materials_and_sections(materials: MaterialConfig | None = None) -> None:
    """定义钢材本构、梁柱纤维截面和梁柱积分规则。"""

    materials = materials or default_material_config()
    ops.uniaxialMaterial(
        "Steel01",
        MAT_ID_STEEL,
        materials.main_frame_yield_strength_mpa,
        materials.elastic_modulus_mpa,
        STEEL_B,
    )

    nfdw, nftw, nfbf, nftf = 10, 5, 15, 5

    define_w_section(11, MAT_ID_STEEL, 650.0, 550.0, 24.0, 14.0, nfdw, nftw, nfbf, nftf)
    define_w_section(12, MAT_ID_STEEL, 650.0, 450.0, 24.0, 14.0, nfdw, nftw, nfbf, nftf)
    define_w_section(13, MAT_ID_STEEL, 550.0, 350.0, 24.0, 14.0, nfdw, nftw, nfbf, nftf)
    define_w_section(14, MAT_ID_STEEL, 450.0, 350.0, 24.0, 14.0, nfdw, nftw, nfbf, nftf)
    define_w_section(15, MAT_ID_STEEL, 450.0, 250.0, 24.0, 14.0, nfdw, nftw, nfbf, nftf)
    define_w_section(16, MAT_ID_STEEL, 450.0, 250.0, 24.0, 14.0, nfdw, nftw, nfbf, nftf)

    define_w_section(21, MAT_ID_STEEL, 450.0, 200.0, 24.0, 16.0, nfdw, nftw, nfbf, nftf)
    define_w_section(22, MAT_ID_STEEL, 450.0, 200.0, 24.0, 16.0, nfdw, nftw, nfbf, nftf)
    define_w_section(23, MAT_ID_STEEL, 450.0, 200.0, 24.0, 16.0, nfdw, nftw, nfbf, nftf)
    define_w_section(24, MAT_ID_STEEL, 450.0, 200.0, 20.0, 16.0, nfdw, nftw, nfbf, nftf)
    define_w_section(25, MAT_ID_STEEL, 400.0, 200.0, 20.0, 16.0, nfdw, nftw, nfbf, nftf)
    define_w_section(26, MAT_ID_STEEL, 400.0, 200.0, 20.0, 16.0, nfdw, nftw, nfbf, nftf)

    define_lobatto_integrations()


def define_lobatto_integrations() -> None:
    """为每层梁柱建立唯一的 Lobatto 积分标签。

    OpenSees 的 section tag 和 beamIntegration tag 共用全局编号空间，
    因此这里显式使用独立积分标签，避免重复定义导致建模失败。
    """

    for story in range(1, 7):
        ops.beamIntegration("Lobatto", COL_INT_TAGS[story], COL_SEC_TAGS[story], NP_INTEGRATION)
        ops.beamIntegration("Lobatto", BEAM_INT_TAGS[story], BEAM_SEC_TAGS[story], NP_INTEGRATION)


def beam_dimensions_for_story(story: int) -> tuple[float, float, float, float]:
    """返回指定楼层梁截面尺寸 ``d, bf, tf, tw``。"""

    if story <= 3:
        return 450.0, 200.0, 24.0, 16.0
    if story == 4:
        return 450.0, 200.0, 20.0, 16.0
    return 400.0, 200.0, 20.0, 16.0


def get_beam_properties(d: float, bf: float, tf: float, tw: float, fy: float = FY) -> tuple[float, float]:
    """根据梁截面尺寸估算惯性矩和屈服弯矩。"""

    dw = d - 2.0 * tf
    ix_web = tw * dw ** 3 / 12.0
    ix_flange = 2.0 * ((bf * tf ** 3 / 12.0) + bf * tf * ((d - tf) / 2.0) ** 2)
    ix = ix_web + ix_flange
    wx = ix / (d / 2.0)
    my = wx * fy
    return ix, my


def create_hybrid_hinge(mat_tag: int, m_y: float, k_theta: float) -> None:
    """建立可更换角钢梁端混合转动铰材料。

    转动铰由一个退化型滞回材料和一个 Steel02 材料并联组成，用于近似
    Zhang 2023 原型中的耗能序列与自复位/耗能组合机制。
    """

    alpha = 0.1
    mp = 1.2 * m_y
    theta_p = 0.009
    theta_u1 = 0.2

    my1 = alpha * m_y
    mp1 = alpha * mp
    k1 = k_theta * 10.0
    theta_y1 = my1 / k1
    mat11 = mat_tag * 10 + 1
    ops.uniaxialMaterial(
        "Hysteretic",
        mat11,
        my1,
        theta_y1,
        mp1,
        theta_p,
        mp1,
        theta_u1,
        -my1,
        -theta_y1,
        -mp1,
        -theta_p,
        -mp1,
        -theta_u1,
        0.5,
        0.4,
        0.0,
        0.0,
        0.1,
    )

    my2 = (1.0 - alpha) * m_y
    mat12 = mat_tag * 10 + 2
    ops.uniaxialMaterial("Steel02", mat12, my2, k_theta, 0.02, 38.0, 0.965, 0.25)
    ops.uniaxialMaterial("Parallel", mat_tag, mat11, mat12)


def define_geometric_transformations() -> None:
    """定义柱 P-Delta 变换和梁线性几何变换。"""

    ops.geomTransf("PDelta", COL_TRANSF_TAG)
    ops.geomTransf("Linear", BEAM_TRANSF_TAG)


def create_columns() -> None:
    """按楼层和柱线建立非线性柱单元。"""

    for story in range(1, 7):
        int_tag = COL_INT_TAGS[story]
        for col in range(1, 6):
            ele_tag = 10000 + 100 * story + col
            node_i = (story - 1) * 100 + col
            node_j = story * 100 + col
            ops.element("forceBeamColumn", ele_tag, node_i, node_j, COL_TRANSF_TAG, int_tag)


def create_standard_beams() -> None:
    """建立普通 MRF 的非线性梁单元。"""

    for story in range(1, 7):
        int_tag = BEAM_INT_TAGS[story]
        for bay in range(1, 5):
            ele_tag = 20000 + 100 * story + bay
            node_i = story * 100 + bay
            node_j = story * 100 + bay + 1
            ops.element("forceBeamColumn", ele_tag, node_i, node_j, BEAM_TRANSF_TAG, int_tag)


def create_angle_beam_assemblies(
    offset: float = 200.0,
    materials: MaterialConfig | None = None,
) -> None:
    """建立可更换耗能角钢框架的梁端角钢组件。

    原始 ``Model_AngleMRF.tcl`` 对 4 跨梁端都设置了角钢转动铰。本函数
    保持该布置：每层一榀框架共有 4 跨 x 2 梁端 = 8 个角钢梁端转动需求，
    对应损失评估中的 ``PRA1`` 至 ``PRA8`` 自定义转角 EDP。
    """

    materials = materials or default_material_config()
    a_rigid = 1.0e5
    e_rigid = materials.elastic_modulus_mpa
    i_rigid = 1.0e8

    for story in range(1, 7):
        int_tag = BEAM_INT_TAGS[story]
        d, bf, tf, tw = beam_dimensions_for_story(story)
        ix, my_beam = get_beam_properties(
            d,
            bf,
            tf,
            tw,
            fy=materials.replaceable_angle_yield_strength_mpa,
        )
        m_y_fc = 0.5 * my_beam

        for bay in range(1, 5):
            x_left = X_COORDS[bay - 1]
            x_right = X_COORDS[bay]
            l_beam = x_right - x_left
            k_theta = 10.0 * materials.elastic_modulus_mpa * ix / l_beam

            x_hinge_l = x_left + offset
            x_hinge_r = x_right - offset
            y = Y_COORDS[story]

            node_col_l = story * 100 + bay
            node_col_r = story * 100 + bay + 1

            node_hinge_l_out = 70000 + story * 100 + bay
            node_hinge_l_in = 80000 + story * 100 + bay
            node_hinge_r_in = 90000 + story * 100 + bay
            node_hinge_r_out = 60000 + story * 100 + bay

            ops.node(node_hinge_l_out, x_hinge_l, y)
            ops.node(node_hinge_l_in, x_hinge_l, y)
            ops.node(node_hinge_r_in, x_hinge_r, y)
            ops.node(node_hinge_r_out, x_hinge_r, y)

            ops.equalDOF(node_hinge_l_out, node_hinge_l_in, 1, 2)
            ops.equalDOF(node_hinge_r_out, node_hinge_r_in, 1, 2)

            ele_rigid_l = 50000 + story * 100 + bay * 10 + 1
            ele_rigid_r = 50000 + story * 100 + bay * 10 + 2
            ops.element(
                "elasticBeamColumn",
                ele_rigid_l,
                node_col_l,
                node_hinge_l_out,
                a_rigid,
                e_rigid,
                i_rigid,
                BEAM_TRANSF_TAG,
            )
            ops.element(
                "elasticBeamColumn",
                ele_rigid_r,
                node_hinge_r_out,
                node_col_r,
                a_rigid,
                e_rigid,
                i_rigid,
                BEAM_TRANSF_TAG,
            )

            mat_tag_l = 30000 + story * 100 + bay * 10 + 1
            mat_tag_r = 30000 + story * 100 + bay * 10 + 2
            create_hybrid_hinge(mat_tag_l, m_y_fc, k_theta)
            create_hybrid_hinge(mat_tag_r, m_y_fc, k_theta)

            ele_hinge_l = 40000 + story * 100 + bay * 10 + 1
            ele_hinge_r = 40000 + story * 100 + bay * 10 + 2
            ops.element("zeroLength", ele_hinge_l, node_hinge_l_out, node_hinge_l_in, "-mat", mat_tag_l, "-dir", 3)
            ops.element("zeroLength", ele_hinge_r, node_hinge_r_out, node_hinge_r_in, "-mat", mat_tag_r, "-dir", 3)

            ele_beam = 20000 + 100 * story + bay
            ops.element(
                "forceBeamColumn",
                ele_beam,
                node_hinge_l_in,
                node_hinge_r_in,
                BEAM_TRANSF_TAG,
                int_tag,
            )


def assign_story_masses(master_y_mass: float, slave_y_mass: float) -> None:
    """给各层主节点和从节点分配质量。"""

    for story in range(1, 7):
        total_mass = sum(load / G for load in P_LOADS)
        master_node = story * 100 + 3
        ops.mass(master_node, total_mass, master_y_mass, 1.0e-9)
        for col in range(1, 6):
            if col == 3:
                continue
            ops.mass(story * 100 + col, 0.0, slave_y_mass, 1.0e-9)


def apply_gravity_pattern(pattern_tag: int = 101) -> None:
    """施加竖向重力荷载并建立常量时间序列。"""

    ops.timeSeries("Constant", pattern_tag)
    ops.pattern("Plain", pattern_tag, pattern_tag)
    for story in range(1, 7):
        for col, vertical_load in enumerate(P_LOADS, start=1):
            node_tag = story * 100 + col
            ops.load(node_tag, 0.0, -vertical_load, 0.0)


def run_gravity_analysis(constraint_handler: str, system_name: str) -> None:
    """执行静力重力分析。

    参数
    ----
    constraint_handler:
        OpenSees 约束处理器名称。
    system_name:
        线性方程求解器名称。
    """

    if constraint_handler == "Penalty":
        ops.constraints("Penalty", 1.0e15, 1.0e15)
    else:
        ops.constraints(constraint_handler)
    ops.numberer("RCM")
    ops.system(system_name)
    ops.test("NormDispIncr", 1.0e-6, 50)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")

    ok = ops.analyze(10)
    if ok != 0:
        raise RuntimeError("Gravity analysis failed")

    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()


def run_modal_analysis(num_modes: int) -> tuple[list[float], list[float]]:
    """执行模态分析并返回圆频率和周期。"""

    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("FullGeneral")
    ops.analysis("Transient")

    eigen_values = ops.eigen("-fullGenLapack", num_modes)
    if isinstance(eigen_values, (int, float)):
        eigen_values = [eigen_values]

    omegas = [math.sqrt(value) for value in eigen_values]
    periods = [2.0 * math.pi / omega for omega in omegas]
    ops.wipeAnalysis()
    return omegas, periods


def apply_rayleigh_damping(omega_1: float, omega_2: float, damping_ratio: float = 0.05) -> tuple[float, float]:
    """按前两阶频率计算 Rayleigh 阻尼系数并施加到模型。"""

    alpha_m = damping_ratio * (2.0 * omega_1 * omega_2) / (omega_1 + omega_2)
    beta_k_init = 2.0 * damping_ratio / (omega_1 + omega_2)
    ops.rayleigh(alpha_m, 0.0, beta_k_init, 0.0)
    return alpha_m, beta_k_init


def read_ground_motion_csv(csv_path: Path) -> tuple[float, list[float]]:
    """读取两列地震动 CSV 文件，返回时间步长和加速度序列。"""

    times: list[float] = []
    accelerations: list[float] = []

    with csv_path.open("r", newline="") as csv_file:
        reader = csv.reader(csv_file)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                time_value = float(str(row[0]).strip())
                accel_value = float(str(row[1]).strip())
            except ValueError:
                continue
            times.append(time_value)
            accelerations.append(accel_value)

    if len(times) < 2:
        raise ValueError(f"Ground motion file has insufficient data: {csv_path}")

    dt = times[1] - times[0]
    return dt, accelerations


def write_acceleration_series(file_path: Path, accelerations: list[float]) -> None:
    """把加速度序列写成 OpenSees Path timeSeries 可读取的单列文件。"""

    with file_path.open("w", newline="") as output_file:
        for accel in accelerations:
            output_file.write(f"{accel}\n")


def configure_transient_analysis(system_name: str, max_iterations: int) -> None:
    """配置 Newmark 动力时程分析。"""

    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system(system_name)
    ops.test("NormDispIncr", 1.0e-5, max_iterations)
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")


def run_transient_analysis(num_steps: int, dt: float, max_iterations: int) -> int:
    """逐步执行动力分析，并在不收敛时尝试备用算法。

    IDA 高强度分析中单步不收敛很常见。这里先按原时间步推进；若某
    一步失败，则依次尝试 NewtonLineSearch、ModifiedNewton 和半步
    长子步，以减少纯数值失败被误判为结构倒塌的概率。
    """

    recovered_failures = 0
    max_recovered_failures = 3
    for _ in range(num_steps):
        ok = ops.analyze(1, dt)
        if ok == 0:
            continue

        for algorithm in ("NewtonLineSearch", "ModifiedNewton"):
            try:
                ops.test("NormDispIncr", 1.0e-5, max_iterations)
                ops.algorithm(algorithm)
                ok = ops.analyze(1, dt)
            except Exception:
                ok = -1
            finally:
                ops.test("NormDispIncr", 1.0e-5, max_iterations)
                ops.algorithm("Newton")
            if ok == 0:
                break

        if ok != 0:
            try:
                ops.test("NormDispIncr", 1.0e-5, max_iterations)
                ops.algorithm("NewtonLineSearch")
                ok_half_1 = ops.analyze(1, dt / 2.0)
                ok_half_2 = ops.analyze(1, dt / 2.0) if ok_half_1 == 0 else ok_half_1
                ok = ok_half_2
            except Exception:
                ok = -1
            finally:
                ops.test("NormDispIncr", 1.0e-5, max_iterations)
                ops.algorithm("Newton")

        if ok != 0:
            return int(ok)
        recovered_failures += 1
        if recovered_failures > max_recovered_failures:
            return -3
    return 0
