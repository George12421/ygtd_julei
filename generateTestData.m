% ---------------- generateTestData.m (优化版：适配聚类预测路由) ----------------
% 用于生成验证算法精度的 Ground Truth 测试数据集 (树状级联序列)
% 结构对齐训练集，并将工况变量 (L, R) 封装入结构体供 Python 直接读取
% -------------------------------------------------------------------------
clear
params = getParams_v3(true); 
flowType = params.flowType;
mpc = params.caseMatpowerStuct;

% --- 测试集核心参数：定义测试场景矩阵 ---
% 每一行代表一个测试场景: [负载比例 LoadScale, 新能源比例 RenewScale]
test_scenarios = [
    1.00, 0.00;  % 场景 1: 纯基准情况 (无新能源)
    1.10, 0.20;  % 场景 2: 高负载 + 低新能源 (系统高压状态)
    0.90, 0.80;  % 场景 3: 低负载 + 高新能源 (易发潮流倒送)
    1.05, 0.50   % 场景 4: 中等负载 + 中等新能源
];
num_scenarios = size(test_scenarios, 1);
max_depth = 5; % 级联最大深度 (根据 IEEE14/39/118 调整)

% --- 自动适配新能源节点 (与训练数据生成一致) ---
all_gen_buses = mpc.gen(:, 1);
solar_template = struct();
wind_template = struct();
if strcmp(params.caseName, 'IEEE14')
    solar_template.bus_numbers = [2]; 
    wind_template.bus_numbers  = [3];
    P_solar_max_list = [40]; 
    P_wind_max_list  = [60];
elseif strcmp(params.caseName, 'IEEE39')
    solar_template.bus_numbers = [30, 31]; 
    wind_template.bus_numbers  = [32, 33];
    P_solar_max_list = [300, 300]; 
    P_wind_max_list  = [400, 400];
elseif strcmp(params.caseName, 'IEEE118')
    solar_template.bus_numbers = [10, 12, 25]; 
    wind_template.bus_numbers  = [26, 31, 46];
    P_solar_max_list = [150, 150, 150]; 
    P_wind_max_list  = [200, 200, 200];
else
    error('请配置当前系统 %s 的新能源母线', params.caseName);
end
renew_buses = [solar_template.bus_numbers, wind_template.bus_numbers];
solar_template.conventional_gens = find(~ismember(all_gen_buses, renew_buses));

% 准备基准电网
[mpc_base, ~, ~] = prepareGridStruct(mpc, flowType); 
numFailures = params.numSamples;
initialFailureIndicesAll = getInitialFailures(numFailures, mpc_base.numInitialLines, 1);

% 基础保存目录：与训练集逻辑对齐
baseTestDataDir = fullfile(params.dataPath, flowType, params.caseName, 'test_cascade_data');
fprintf('信息: 准备生成 Ground Truth 测试序列 (最大级联深度 M=%d)。\n', max_depth);

% 限制并行worker数以避免内存不足
numWorkers = 8; 
if isempty(gcp('nocreate'))
    parpool(numWorkers);
end

total_sequences_generated = 0;

% =========================================================================
% 【优化1】外层循环：遍历初始故障 (与训练集文件结构 failure_xxxx 完全对齐)
% =========================================================================
for jj_fail = 0:numFailures-1
    kk_fail = jj_fail; 
    initialFailureIndices = initialFailureIndicesAll(:,jj_fail+1);
    
    % 在 test_cascade_data 下创建 failure_xxxx 文件夹
    failureDir = fullfile(baseTestDataDir, sprintf('failure_%04d', kk_fail));
    if ~exist(failureDir, 'dir'); mkdir(failureDir); end
    
    fprintf('\n>>> 开始处理初始故障: %04d <<<\n', kk_fail);
    
    % =========================================================================
    % 【优化1】内层循环：遍历设定的测试场景 (L, R)
    % =========================================================================
    for s_idx = 1:num_scenarios
        curr_L = test_scenarios(s_idx, 1);
        curr_R = test_scenarios(s_idx, 2);
        
        l_str = strrep(sprintf('%.2f', curr_L), '.', 'p');
        r_str = strrep(sprintf('%.2f', curr_R), '.', 'p');
        
        % 构建当前场景的新能源和负载状态
        temp_solar = solar_template;
        temp_solar.power_mw_list = P_solar_max_list * curr_R;
        temp_wind = wind_template;
        temp_wind.power_mw_list = P_wind_max_list * curr_R;
        
        mpc_with_re = applyHybridRenewables(mpc_base, temp_solar, temp_wind);
        mpc_final = scaleLoadGenProfile(mpc_with_re, curr_L);
        
        % 生成树状级联序列
        all_sequences = powerCascadeTree(mpc_final, initialFailureIndices, flowType, max_depth);
        
        if ~isempty(all_sequences)
            for seq_idx = 1:length(all_sequences)
                % 【优化2】核心改进：将宏观特征打包到保存的级联序列数据结构中
                seq_data = all_sequences{seq_idx};
                seq_data.LoadScale = curr_L;        % 存入负载比例
                seq_data.RenewScale = curr_R;       % 存入新能源比例
                seq_data.InitialFailure = kk_fail;  % 存入初始故障ID
                
                % 【优化3】扁平化规范命名：cascade_Lxxx_Rxxx_seqYYY.mat
                fileName = sprintf('cascade_L%s_R%s_seq%04d.mat', l_str, r_str, seq_idx);
                saveLocation = fullfile(failureDir, fileName);
                
                % 使用 MATLAB 原生 save 确保结构体可以被正确包裹并被 Python scipy 读取
                save(saveLocation, 'seq_data');
            end
            
            total_sequences_generated = total_sequences_generated + length(all_sequences);
            fprintf('  - [场景 L:%.2f, R:%.2f] 生成了 %d 条序列。\n', curr_L, curr_R, length(all_sequences));
        end
    end
end
fprintf('\n======================================================\n');
fprintf('--- 所有多场景测试数据集生成完毕！共计 %d 条序列 ---\n', total_sequences_generated);
fprintf('======================================================\n');