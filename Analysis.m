clc; clear; rng(1)


%% PARAMETRI CONTROLLABILI
score = [0.2, 0.6]; %VADER
selected_words = 200; %FEATURE SELECTION
train = 0.8; %DECISION TREE
leaf = 5; %DECISION TREE -> stesso valore per DT e CV
TestSets = 5; %CROSS VALIDATION
transaction_costs = 0.0015;
word_freq = 8; %2) freq 
filtro = 8; %6) FILTRO FREQUENZA MINIMA
MA = 5; %9)MOVING AVERAGE
Ticker = "JPM"; %azione principale
Ticker_Mkt = "^DJI"; %benchmark
confusion_chart = 1; %1 = display; 0 = non display
wannaplot = 1; %1 = plotta; 0 = non plottare


%% LOAD NEWS DATASET
load('JPM.mat');

T.published = datetime(T.published, ...
    'InputFormat','yyyy-MM-dd''T''HH:mm:ss''Z''', ...
    'TimeZone','UTC');
T = sortrows(T, 'published');
T.text = string(T.title) + " " + string(T.description);



%% VADER SENTIMENT LABELING 
texts = string(T.text);
nDocs = numel(texts);

compoundScore = NaN(nDocs,1);

for i = 1:nDocs
    txt = strtrim(texts(i));

    if strlength(txt) == 0
        compoundScore(i) = 0;
        continue
    end

    doc = tokenizedDocument(txt);
    s = vaderSentimentScores(doc);

    % CASO 1: output numerico scalare
    if isnumeric(s) && isscalar(s)
        compoundScore(i) = s;

    % CASO 2: output struct con campo Compound / compound
    elseif isstruct(s)
        fn = fieldnames(s);
        fnLow = lower(string(fn));

        idxComp = find(contains(fnLow,"compound"),1);

        if ~isempty(idxComp)
            compoundScore(i) = s.(fn{idxComp});
        else
            error('Struct VADER senza campo compound riconoscibile.')
        end

    else
        error('Formato output di vaderSentimentScores non riconosciuto nella tua versione di MATLAB.')
    end
end

% soglie
SignalVader = strings(nDocs,1);
SignalVader(compoundScore >=  score(2)) = "buy";
SignalVader(compoundScore <= score(1)) = "sell";
SignalVader(compoundScore > score(1) & compoundScore < score(2)) = "hold";

T.VaderCompound = compoundScore;
T.Signal = categorical(SignalVader, ["buy","hold","sell"]);

fprintf('\n--- VADER labeling summary ---\n');
disp(categories(T.Signal))
disp(countcats(T.Signal))

wordcloud(T.text)

%% DATA PROCESSING & PRE-PROCESSING
[docsClean, bow, X, vocab, docsTokens, idxTextValid] = preprocessMassiveNewsPaperLike(T);
T = T(idxTextValid,:);
Y = T.Signal;
wordcloud(vocab)
disp(categories(Y))
disp(countcats(Y))

%% FEATURE SELECTION
Xbin = X > 0;
ig = computeInformationGain(Xbin, Y);
[igSorted, order] = sort(ig, 'descend'); %IG (in ordine decrescente); order = posizione originale di quei valori dentro IG

topK = selected_words; %parametro controllabile
selectedIdx = order(1:topK); %prime n parole selezionate con IG più alto -> in valore
Xsel = Xbin(:, selectedIdx); %news con le prime n parole
selectedTerms = vocab(selectedIdx); %prime n parole selezionate con IG più alto -> in parole

topTermsTable = table(selectedTerms(:), igSorted(1:topK), ...
    'VariableNames', {'Term','InformationGain'});
disp(topTermsTable(1:20,:))

%% DECISION TREE
nObs = size(Xsel,1);
splitPoint = floor(train*nObs); %train è un parametro controllabile

Xtrain = full(double(Xsel(1:splitPoint,:)));
Ytrain = Y(1:splitPoint);

Xtest = full(double(Xsel(splitPoint+1:end,:)));
Ytest = Y(splitPoint+1:end);

treeMdl = fitctree(Xtrain, Ytrain, ...
    'SplitCriterion','gdi', ...
    'MinLeafSize',leaf, ...
    'Surrogate','off');

view(treeMdl,'Mode','graph');
Ypred = predict(treeMdl, Xtest); %predice tramite regressione

%% TEST METRICS
acc = mean(Ypred == Ytest);
fprintf('Test accuracy: %.4f\n', acc);

if confusion_chart == 1
    figure('Name','Confusion Matrix','Color','k');
    cm = confusionchart(Ytest, Ypred);

    cm.Title = 'Confusion matrix - JPM news classification';
    cm.RowSummary = 'off';
    cm.ColumnSummary = 'off';
    cm.Normalization = 'row-normalized';

    cm.FontName = 'Arial';
    cm.FontSize = 12;

    cm.DiagonalColor = [0.20 0.60 0.80];
    cm.OffDiagonalColor = [0.85 0.85 0.85];
end

cats = categories(Ytest);
fprintf('\n--- Per-class metrics ---\n');
for k = 1:numel(cats)
    tp = sum(Ypred == cats{k} & Ytest == cats{k});
    fp = sum(Ypred == cats{k} & Ytest ~= cats{k});
    fn = sum(Ypred ~= cats{k} & Ytest == cats{k});

    prec = tp / max(tp + fp, 1);
    rec  = tp / max(tp + fn, 1);
    f1   = 2 * prec * rec / max(prec + rec, 1e-9);

    fprintf('%s — Precision: %.2f  Recall: %.2f  F1: %.2f\n', ...
        cats{k}, prec, rec, f1);
end

%% CROSS-VALIDATION
cv = cvpartition(Ytrain, 'KFold', TestSets); %divisione del set in "Kfold" parti random
cvAccVec = zeros(cv.NumTestSets,1);

for k = 1:cv.NumTestSets
    idxTr = training(cv,k);
    idxVa = test(cv,k);

    mdlCV = fitctree(Xtrain(idxTr,:), Ytrain(idxTr), ...
        'SplitCriterion','gdi', ...
        'MinLeafSize',leaf, ...
        'Surrogate','off');

    YvaPred = predict(mdlCV, Xtrain(idxVa,:));
    cvAccVec(k) = mean(YvaPred == Ytrain(idxVa));
end

cvAcc = mean(cvAccVec);
fprintf('CV accuracy Tree: %.4f\n', cvAcc);



%% 1) PREPARA DATE DELLE NEWS E PREZZI
T_terms = T;
T_terms.newsDay = dateshift(T_terms.published, 'start', 'day');

fromDate = "2025-01-01";
toDate   = "2026-01-02";

Price = getYahoo_2(Ticker, fromDate, toDate);
Price.Date = datetime(Price.Date);
Price.Date.TimeZone = 'UTC';
Price.Day = dateshift(Price.Date, 'start', 'day');
Price = sortrows(Price, 'Day');

Mkt = getYahoo_2(Ticker_Mkt, fromDate, toDate);
Mkt.Date = datetime(Mkt.Date);
Mkt.Date.TimeZone = 'UTC';
Mkt.Day = dateshift(Mkt.Date, 'start', 'day');
Mkt = sortrows(Mkt, 'Day');

Price.LogRet = [NaN; diff(log(Price.Close))];
Mkt.MRKT = [NaN; diff(log(Mkt.Close))];

%% 2) COSTRUISCI LA SERIE GIORNALIERA DELLA FREQUENZA n(t) DI OGNI TERMINE
tradeDays = Price.Day;
nTradeDays = numel(tradeDays);

% usa il numero reale di feature nella matrice
nTerms = size(Xsel, 2);

if ~exist('selectedTerms','var') || isempty(selectedTerms) || numel(selectedTerms) ~= nTerms
    selectedTerms = string(vocab(selectedIdx));
end

TermFreq = zeros(nTradeDays, nTerms);

for i = 1:height(T_terms)
    % trova il primo giorno di trading >= giorno della news
    idxDay = find(tradeDays >= T_terms.newsDay(i), 1, 'first');

    if ~isempty(idxDay)
        % forza vettore riga 1 x nTerms
        rowVec = full(double(Xsel(i, :)));
        rowVec = rowVec(:)';

        TermFreq(idxDay, :) = TermFreq(idxDay, :) + rowVec;
    end
end

DailyTerms = array2table(TermFreq, ...
    'VariableNames', matlab.lang.makeValidName(string(selectedTerms)));
DailyTerms.Date = tradeDays;
DailyTerms = movevars(DailyTerms, 'Date', 'Before', 1);

totalFreq = sum(TermFreq, 1);
keepTerms = totalFreq >= word_freq; %selezione delle parole citate più di "word_freq" volte

%% 3) ALLINEA PREZZI E FREQUENZE
PriceJoin = Price(:, {'Day','Close','LogRet'});
PriceJoin.Properties.VariableNames{'Day'} = 'Date';
MktJoin = Mkt(:, {'Day','MRKT'});
MktJoin.Properties.VariableNames{'Day'} = 'Date';

Daily = outerjoin(DailyTerms, PriceJoin, ...
    'Keys', 'Date', ...
    'MergeKeys', true, ...
    'Type', 'left');

Daily = outerjoin(Daily, MktJoin, ...
    'Keys', 'Date', ...
    'MergeKeys', true, ...
    'Type', 'left');


Daily = sortrows(Daily, 'Date');

%% 4) ESTRAZIONE DELLE REGOLE DAL DECISION TREE
Rules = extractBinaryTermRules(treeMdl, string(selectedTerms));
Rules = Rules(~cellfun(@isempty, {Rules.posTerms})); % rimozione eventuali regole vuote

% rimozione duplicati
ruleKeys = strings(numel(Rules),1);
for r = 1:numel(Rules)
    tt = sort(string(Rules(r).posTerms));
    ruleKeys(r) = string(Rules(r).classLabel) + "||" + strjoin(tt, "+");
end
[~, ia] = unique(ruleKeys, 'stable'); %salva i termini singoli
Rules = Rules(ia);

fprintf('\n--- Extracted rules from tree ---\n');
fprintf('Number of unique rules: %d\n', numel(Rules));
for r = 1:min(20,numel(Rules))
    fprintf('%2d) %-5s : %s\n', r, string(Rules(r).classLabel), ...
        strjoin(string(Rules(r).posTerms), ' + '));
end

%% 5) COSTRUZIONE DI n(t) PER OGNI REGOLA
% Ogni regola compare in un documento se tutti i suoi termini positivi
% sono presenti nel documento.
% la regola ci dice: quando in una news compaiono questi termini insieme, allora spesso nel training la classe era questa

nRules = numel(Rules);
RuleFreq = zeros(nTradeDays, nRules);

ruleNames = strings(nRules,1);
ruleClass = strings(nRules,1);

% mappa termine -> colonna di Xsel
termNameToCol = containers.Map(cellstr(string(selectedTerms)), num2cell(1:nTerms)); %costruzione del dizionario

for r = 1:nRules
    posTerms = string(Rules(r).posTerms); %salva i termini che definiscono ogni regola
    ruleClass(r) = string(Rules(r).classLabel); %salva la classe predetta da quella regola
    ruleNames(r) = strjoin(sort(posTerms), "+"); %unisce i termini

    cols = [];
    okRule = true;

    for t = 1:numel(posTerms)
        key = char(posTerms(t));
        if isKey(termNameToCol, key)
            cols(end+1) = termNameToCol(key);
        else
            okRule = false;
            break
        end
    end

    if ~okRule || isempty(cols)
        continue
    end

    % la regola è vera se tutti i termini della regola sono presenti
    occurs = all(Xsel(:, cols) > 0, 2);

    for i = 1:height(T_terms)
        idxDay = find(tradeDays >= T_terms.newsDay(i), 1, 'first');
        if ~isempty(idxDay) && occurs(i)
            RuleFreq(idxDay, r) = RuleFreq(idxDay, r) + 1;
        end
    end
end

%% 6) FILTRO
totalRuleFreq = sum(RuleFreq, 1);
keepRules = totalRuleFreq >= filtro;

RuleFreq = RuleFreq(:, keepRules);
ruleNames = ruleNames(keepRules);
ruleClass = ruleClass(keepRules);

fprintf('\n--- Rule frequency filter ---\n');
fprintf('Rules before filter: %d\n', nRules);
fprintf('Rules after  filter: %d\n', numel(ruleNames));

if isempty(ruleNames)
    error('Nessuna regola supera la soglia di frequenza minima.');
end

DailyRules = array2table(RuleFreq, ...
    'VariableNames', matlab.lang.makeValidName(string(ruleNames)));
DailyRules.Date = tradeDays;
DailyRules = movevars(DailyRules, 'Date', 'Before', 1);

%% 7) ALLINEA PREZZI, FREQUENZE DELLE REGOLE E MARKET RETURN
PriceJoin = Price(:, {'Day','Close','LogRet'});
PriceJoin.Properties.VariableNames{'Day'} = 'Date';

MktJoin = Mkt(:, {'Day','MRKT'});
MktJoin.Properties.VariableNames{'Day'} = 'Date';

Daily = outerjoin(DailyRules, PriceJoin, ...
    'Keys', 'Date', ...
    'MergeKeys', true, ...
    'Type', 'left');

Daily = outerjoin(Daily, MktJoin, ...
    'Keys', 'Date', ...
    'MergeKeys', true, ...
    'Type', 'left');

Daily = sortrows(Daily, 'Date');

% Monday dummy
Daily.NWK = double(weekday(Daily.Date) == 2);

%% 8) COSTRUISCI I PORTAFOGLI BUY / HOLD / SELL DALLE REGOLE
buyRulesIdx  = find(ruleClass == "buy");
holdRulesIdx = find(ruleClass == "hold");
sellRulesIdx = find(ruleClass == "sell");

fprintf('\n--- Portfolio composition from tree rules ---\n');
fprintf('Buy rules:  %d\n', numel(buyRulesIdx));
fprintf('Hold rules: %d\n', numel(holdRulesIdx));
fprintf('Sell rules: %d\n', numel(sellRulesIdx));

Daily.BuyPort_n  = zeros(height(Daily),1);
Daily.HoldPort_n = zeros(height(Daily),1);
Daily.SellPort_n = zeros(height(Daily),1);

ruleVarNames = Daily.Properties.VariableNames(2 : 1+numel(ruleNames)); % dopo Date

for j = buyRulesIdx(:)'
    Daily.BuyPort_n = Daily.BuyPort_n + Daily.(ruleVarNames{j});
end
for j = holdRulesIdx(:)'
    Daily.HoldPort_n = Daily.HoldPort_n + Daily.(ruleVarNames{j});
end
for j = sellRulesIdx(:)'
    Daily.SellPort_n = Daily.SellPort_n + Daily.(ruleVarNames{j});
end

%% 9) MA(N) E DELTA n(t)
% Il paper usa: Δn(t,Δt) = n(t) - N(t-1,Δt), con Δt = 5

w = MA;

Daily.BuyPrev5  = NaN(height(Daily),1);
Daily.HoldPrev5 = NaN(height(Daily),1);
Daily.SellPrev5 = NaN(height(Daily),1);

for i = (w+1):height(Daily)
    Daily.BuyPrev5(i)  = mean(Daily.BuyPort_n(i-w:i-1),  'omitnan');
    Daily.HoldPrev5(i) = mean(Daily.HoldPort_n(i-w:i-1), 'omitnan');
    Daily.SellPrev5(i) = mean(Daily.SellPort_n(i-w:i-1), 'omitnan');
end

Daily.dBuy  = Daily.BuyPort_n  - Daily.BuyPrev5;
Daily.dHold = Daily.HoldPort_n - Daily.HoldPrev5;
Daily.dSell = Daily.SellPort_n - Daily.SellPrev5;


%% 9bis) MEAN RELATIVE CHANGE FOR OLS SECTION
% replica della sezione regressiva del paper,

Daily.xBuy  = NaN(height(Daily),1);
Daily.xHold = NaN(height(Daily),1);
Daily.xSell = NaN(height(Daily),1);

idx = Daily.BuyPrev5 ~= 0 & ~isnan(Daily.BuyPrev5);
Daily.xBuy(idx) = Daily.dBuy(idx) ./ Daily.BuyPrev5(idx);

idx = Daily.HoldPrev5 ~= 0 & ~isnan(Daily.HoldPrev5);
Daily.xHold(idx) = Daily.dHold(idx) ./ Daily.HoldPrev5(idx);

idx = Daily.SellPrev5 ~= 0 & ~isnan(Daily.SellPrev5);
Daily.xSell(idx) = Daily.dSell(idx) ./ Daily.SellPrev5(idx);

%% 9ter) POSITIVE AND NEGATIVE COMPONENTS OF MEAN RELATIVE CHANGE
% Paper-like decomposition:
% x_pos = x if x > 0, else 0
% x_neg = x if x < 0, else 0

Daily.xBuy_pos  = zeros(height(Daily),1);
Daily.xBuy_neg  = zeros(height(Daily),1);
Daily.xHold_pos = zeros(height(Daily),1);
Daily.xHold_neg = zeros(height(Daily),1);
Daily.xSell_pos = zeros(height(Daily),1);
Daily.xSell_neg = zeros(height(Daily),1);

idx = ~isnan(Daily.xBuy) & (Daily.xBuy > 0);
Daily.xBuy_pos(idx) = Daily.xBuy(idx);

idx = ~isnan(Daily.xBuy) & (Daily.xBuy < 0);
Daily.xBuy_neg(idx) = Daily.xBuy(idx);

idx = ~isnan(Daily.xHold) & (Daily.xHold > 0);
Daily.xHold_pos(idx) = Daily.xHold(idx);

idx = ~isnan(Daily.xHold) & (Daily.xHold < 0);
Daily.xHold_neg(idx) = Daily.xHold(idx);

idx = ~isnan(Daily.xSell) & (Daily.xSell > 0);
Daily.xSell_pos(idx) = Daily.xSell(idx);

idx = ~isnan(Daily.xSell) & (Daily.xSell < 0);
Daily.xSell_neg(idx) = Daily.xSell(idx);
%% 10) N(T)TT STRATEGY
% Regola del paper:
% se Δn(t) > 0  -> short
% se Δn(t) < 0  -> long
% ritorno su t+1:
% short: ln p(t) - ln p(t+1)
% long : ln p(t+1) - ln p(t)
%
% Transaction cost paper-like adattato:
% costo applicato quando la posizione cambia.
% 0.0015 = 0.15%
% 0.0020 = 0.20%
tc = transaction_costs;

Daily.NextRet = [Daily.LogRet(2:end); NaN];
Daily.NextRet = Daily.NextRet(:);

% BUY portfolio
Daily.BuySignal = zeros(height(Daily),1);
Daily.BuySignal(Daily.dBuy > 0) = -1;   % short
Daily.BuySignal(Daily.dBuy < 0) =  1;   % long

Daily.BuyRetGross = Daily.BuySignal .* Daily.NextRet;
Daily.BuyTurnover = [abs(Daily.BuySignal(1)); abs(diff(Daily.BuySignal))];
Daily.BuyCost = tc * Daily.BuyTurnover;
Daily.BuyRet = Daily.BuyRetGross - Daily.BuyCost;

% HOLD portfolio
Daily.HoldSignal = zeros(height(Daily),1);
Daily.HoldSignal(Daily.dHold > 0) = -1;
Daily.HoldSignal(Daily.dHold < 0) =  1;

Daily.HoldRetGross = Daily.HoldSignal .* Daily.NextRet;
Daily.HoldTurnover = [abs(Daily.HoldSignal(1)); abs(diff(Daily.HoldSignal))];
Daily.HoldCost = tc * Daily.HoldTurnover;
Daily.HoldRet = Daily.HoldRetGross - Daily.HoldCost;

% SELL portfolio
Daily.SellSignal = zeros(height(Daily),1);
Daily.SellSignal(Daily.dSell > 0) = -1;
Daily.SellSignal(Daily.dSell < 0) =  1;

Daily.SellRetGross = Daily.SellSignal .* Daily.NextRet;
Daily.SellTurnover = [abs(Daily.SellSignal(1)); abs(diff(Daily.SellSignal))];
Daily.SellCost = tc * Daily.SellTurnover;
Daily.SellRet = Daily.SellRetGross - Daily.SellCost;

%% 11) BENCHMARK BUY-AND-HOLD + TRANSACTION COST
% Buy&Hold entra long una volta sola e poi resta investito
Daily.BHSignal = ones(height(Daily),1);
Daily.BHRetGross = Daily.NextRet;
Daily.BHTurnover = [1; zeros(height(Daily)-1,1)];
Daily.BHCost = tc * Daily.BHTurnover;
Daily.BHRet = Daily.BHRetGross - Daily.BHCost;

%% 12) DOW JONES STRATEGY
% La strategia usa il segno del rendimento di mercato del giorno corrente
% per decidere la posizione del giorno successivo:
% se MRKT(t) > 0 -> short (il mercato è salito, ci aspettiamo correzione)
% se MRKT(t) < 0 -> long  (il mercato è sceso, ci aspettiamo rimbalzo)

Daily.DJSignal = zeros(height(Daily),1);
Daily.DJSignal(Daily.MRKT > 0) = -1;  % short
Daily.DJSignal(Daily.MRKT < 0) =  1;  % long

Daily.DJRetGross = Daily.DJSignal .* Daily.NextRet;
Daily.DJTurnover = [abs(Daily.DJSignal(1)); abs(diff(Daily.DJSignal))];
Daily.DJCost     = tc * Daily.DJTurnover;
Daily.DJRet      = Daily.DJRetGross - Daily.DJCost;
Daily.CumDJ      = exp(cumsum(fillmissing(Daily.DJRet, 'constant', 0)));

validDJ = ~isnan(Daily.DJRet);

fprintf('\n--- Dow Jones Strategy summary ---\n');
fprintf('Mean DJ return:       %.4f\n', mean(Daily.DJRet(validDJ)));
fprintf('Std  DJ return:       %.4f\n', std(Daily.DJRet(validDJ)));
fprintf('Final Cum DJ:         %.4f\n', Daily.CumDJ(find(~isnan(Daily.CumDJ),1,'last')));

%% 13) RANDOM BENCHMARK
nRand = 1000;
nDays = height(Daily);

nextRetVec = Daily.NextRet(:);

randFinalCum = zeros(nRand,1);
randMeanRet  = zeros(nRand,1);
randStdRet   = zeros(nRand,1);

RandRetMatrix = NaN(nDays, nRand);

for r = 1:nRand
    randSignal = randsample([-1 0 1], nDays, true);
    randSignal = randSignal(:);

    randRetGross = randSignal .* nextRetVec;

    randTurnover = [abs(randSignal(1)); abs(diff(randSignal))];
    randCost = tc * randTurnover;

    randRet = randRetGross - randCost;

    RandRetMatrix(:, r) = randRet;

    validRand = ~isnan(randRet);
    randMeanRet(r) = mean(randRet(validRand));
    randStdRet(r)  = std(randRet(validRand));

    randCum = exp(cumsum(fillmissing(randRet, 'constant', 0)));
    randFinalCum(r) = randCum(find(~isnan(randCum),1,'last'));
end

Daily.RandomRetMean = mean(RandRetMatrix, 2, 'omitnan');
Daily.CumRandomMean = exp(cumsum(fillmissing(Daily.RandomRetMean, 'constant', 0)));

fprintf('\n--- Random benchmark summary ---\n');
fprintf('Random strategies simulated: %d\n', nRand);
fprintf('Mean random return (avg across strategies): %.4f\n', mean(randMeanRet));
fprintf('Std random return  (avg across strategies): %.4f\n', mean(randStdRet));
fprintf('Mean final cumulative random strategy: %.4f\n', mean(randFinalCum));
fprintf('Median final cumulative random strategy: %.4f\n', median(randFinalCum));
fprintf('Std final cumulative random strategy: %.4f\n', std(randFinalCum));

%% 14) PERFORMANCE CUMULATA
Daily.CumBuyPort  = exp(cumsum(fillmissing(Daily.BuyRet,  'constant', 0)));
Daily.CumHoldPort = exp(cumsum(fillmissing(Daily.HoldRet, 'constant', 0)));
Daily.CumSellPort = exp(cumsum(fillmissing(Daily.SellRet, 'constant', 0)));
Daily.CumBH       = exp(cumsum(fillmissing(Daily.BHRet,   'constant', 0)));

%% 15) SUMMARY STATS
validBuy  = ~isnan(Daily.BuyRet);
validHold = ~isnan(Daily.HoldRet);
validSell = ~isnan(Daily.SellRet);
validBH   = ~isnan(Daily.BHRet);

fprintf('\n--- Portfolio trading summary ---\n');
fprintf('Mean Buy portfolio return:  %.4f\n', mean(Daily.BuyRet(validBuy)));
fprintf('Mean Hold portfolio return: %.4f\n', mean(Daily.HoldRet(validHold)));
fprintf('Mean Sell portfolio return: %.4f\n', mean(Daily.SellRet(validSell)));
fprintf('Mean Buy&Hold return:       %.4f\n', mean(Daily.BHRet(validBH)));

fprintf('Std Buy portfolio return:   %.4f\n', std(Daily.BuyRet(validBuy)));
fprintf('Std Hold portfolio return:  %.4f\n', std(Daily.HoldRet(validHold)));
fprintf('Std Sell portfolio return:  %.4f\n', std(Daily.SellRet(validSell)));
fprintf('Std Buy&Hold return:        %.4f\n', std(Daily.BHRet(validBH)));

fprintf('Final Cum Buy portfolio:    %.4f\n', Daily.CumBuyPort(find(~isnan(Daily.CumBuyPort),1,'last')));
fprintf('Final Cum Hold portfolio:   %.4f\n', Daily.CumHoldPort(find(~isnan(Daily.CumHoldPort),1,'last')));
fprintf('Final Cum Sell portfolio:   %.4f\n', Daily.CumSellPort(find(~isnan(Daily.CumSellPort),1,'last')));
fprintf('Final Cum Buy&Hold:         %.4f\n', Daily.CumBH(find(~isnan(Daily.CumBH),1,'last')));
fprintf('Final Cum Random mean:      %.4f\n', Daily.CumRandomMean(find(~isnan(Daily.CumRandomMean),1,'last')));
fprintf('Final Cum Dow Jones:        %.4f\n', Daily.CumDJ(find(~isnan(Daily.CumDJ),1,'last')));
fprintf('Mean Final Cum Random:      %.4f\n', mean(randFinalCum));
fprintf('Median Final Cum Random:    %.4f\n', median(randFinalCum));

%% 16) STATISTICAL TESTS
% Test sulla media dei rendimenti giornalieri:
% H0: mean(portfolio returns) = mean(benchmark returns)

% benchmark random medio giornaliero
randBenchRet = Daily.RandomRetMean;

% allinea ed elimina NaN
validBuyRand  = ~isnan(Daily.BuyRet)  & ~isnan(randBenchRet);
validHoldRand = ~isnan(Daily.HoldRet) & ~isnan(randBenchRet);
validSellRand = ~isnan(Daily.SellRet) & ~isnan(randBenchRet);

validBuyBH  = ~isnan(Daily.BuyRet)  & ~isnan(Daily.BHRet);
validHoldBH = ~isnan(Daily.HoldRet) & ~isnan(Daily.BHRet);
validSellBH = ~isnan(Daily.SellRet) & ~isnan(Daily.BHRet);

validDJRand = ~isnan(Daily.DJRet) & ~isnan(randBenchRet);
validDJBH   = ~isnan(Daily.DJRet) & ~isnan(Daily.BHRet);

% PORTFOLIO vs RANDOM
[~, pBuyRand, ~, statsBuyRand] = ttest(Daily.BuyRet(validBuyRand),  randBenchRet(validBuyRand));
[~, pHoldRand, ~, statsHoldRand] = ttest(Daily.HoldRet(validHoldRand), randBenchRet(validHoldRand));
[~, pSellRand, ~, statsSellRand] = ttest(Daily.SellRet(validSellRand), randBenchRet(validSellRand));

% PORTFOLIO vs BUY & HOLD
[~, pBuyBH, ~, statsBuyBH] = ttest(Daily.BuyRet(validBuyBH),  Daily.BHRet(validBuyBH));
[~, pHoldBH, ~, statsHoldBH] = ttest(Daily.HoldRet(validHoldBH), Daily.BHRet(validHoldBH));
[~, pSellBH, ~, statsSellBH] = ttest(Daily.SellRet(validSellBH), Daily.BHRet(validSellBH));

% PORTFOLIO VS DOW JNOES
[~, pDJRand, ~, statsDJRand] = ttest(Daily.DJRet(validDJRand), randBenchRet(validDJRand));
[~, pDJBH,   ~, statsDJBH]   = ttest(Daily.DJRet(validDJBH),   Daily.BHRet(validDJBH));

fprintf('\n--- Statistical tests: portfolio vs random benchmark ---\n');
fprintf('Buy  vs Random: t-stat = %.4f, p-value = %.4f %s\n',  statsBuyRand.tstat,  pBuyRand, getSigStars(pBuyRand));
fprintf('Hold vs Random: t-stat = %.4f, p-value = %.4f %s\n', statsHoldRand.tstat, pHoldRand, getSigStars(pHoldRand));
fprintf('Sell vs Random: t-stat = %.4f, p-value = %.4f %s\n', statsSellRand.tstat, pSellRand, getSigStars(pSellRand));

fprintf('\n--- Statistical tests: portfolio vs buy-and-hold ---\n');
fprintf('Buy  vs Buy&Hold: t-stat = %.4f, p-value = %.4f %s\n',  statsBuyBH.tstat, pBuyBH, getSigStars(pBuyBH));
fprintf('Hold vs Buy&Hold: t-stat = %.4f, p-value = %.4f %s\n', statsHoldBH.tstat, pHoldBH, getSigStars(pHoldBH));
fprintf('Sell vs Buy&Hold: t-stat = %.4f, p-value = %.4f %s\n', statsSellBH.tstat, pSellBH, getSigStars(pSellBH));

fprintf('\n--- Statistical tests: Dow Jones strategy ---\n');
fprintf('DJ vs Random:   t-stat = %.4f,  p-value = %.4f %s\n', statsDJRand.tstat, pDJRand, getSigStars(pDJRand));
fprintf('DJ vs Buy&Hold: t-stat = %.4f,  p-value = %.4f %s\n', statsDJBH.tstat,   pDJBH, getSigStars(pDJBH));

%% 17) OLS REGRESSIONS PAPER-LIKE
% Dependent variable: return of each TTT portfolio
% Regressors:
%   positive mean relative change
%   negative mean relative change
%   market return (DJIA)
%   Monday dummy (NWK)

% BUY PORTFOLIO REGRESSION
validBuyOLS = ~isnan(Daily.BuyRet)  & ...
              ~isnan(Daily.xBuy_pos) & ...
              ~isnan(Daily.xBuy_neg) & ...
              ~isnan(Daily.MRKT) & ...
              ~isnan(Daily.NWK);

TblBuy = table( ...
    Daily.BuyRet(validBuyOLS), ...
    Daily.xBuy_pos(validBuyOLS), ...
    Daily.xBuy_neg(validBuyOLS), ...
    Daily.MRKT(validBuyOLS), ...
    Daily.NWK(validBuyOLS), ...
    'VariableNames', {'Ret','Xpos','Xneg','MRKT','NWK'});

mdlBuyOLS = fitlm(TblBuy, 'Ret ~ Xpos + Xneg + MRKT + NWK');

% HOLD PORTFOLIO REGRESSION
validHoldOLS = ~isnan(Daily.HoldRet)  & ...
               ~isnan(Daily.xHold_pos) & ...
               ~isnan(Daily.xHold_neg) & ...
               ~isnan(Daily.MRKT) & ...
               ~isnan(Daily.NWK);

TblHold = table( ...
    Daily.HoldRet(validHoldOLS), ...
    Daily.xHold_pos(validHoldOLS), ...
    Daily.xHold_neg(validHoldOLS), ...
    Daily.MRKT(validHoldOLS), ...
    Daily.NWK(validHoldOLS), ...
    'VariableNames', {'Ret','Xpos','Xneg','MRKT','NWK'});

mdlHoldOLS = fitlm(TblHold, 'Ret ~ Xpos + Xneg + MRKT + NWK');

% SELL PORTFOLIO REGRESSION
validSellOLS = ~isnan(Daily.SellRet)  & ...
               ~isnan(Daily.xSell_pos) & ...
               ~isnan(Daily.xSell_neg) & ...
               ~isnan(Daily.MRKT) & ...
               ~isnan(Daily.NWK);

TblSell = table( ...
    Daily.SellRet(validSellOLS), ...
    Daily.xSell_pos(validSellOLS), ...
    Daily.xSell_neg(validSellOLS), ...
    Daily.MRKT(validSellOLS), ...
    Daily.NWK(validSellOLS), ...
    'VariableNames', {'Ret','Xpos','Xneg','MRKT','NWK'});

mdlSellOLS = fitlm(TblSell, 'Ret ~ Xpos + Xneg + MRKT + NWK');

%% PRINT REGRESSION SUMMARIES
fprintf('\n--- OLS regression: BUY portfolio ---\n');
disp(mdlBuyOLS)

fprintf('\n--- OLS regression: HOLD portfolio ---\n');
disp(mdlHoldOLS)

fprintf('\n--- OLS regression: SELL portfolio ---\n');
disp(mdlSellOLS)

%% COMPACT COEFFICIENT TABLES WITH SIGNIFICANCE STARS
fprintf('\n--- BUY portfolio coefficients ---\n');
printOLSWithStars(mdlBuyOLS);

fprintf('\n--- HOLD portfolio coefficients ---\n');
printOLSWithStars(mdlHoldOLS);

fprintf('\n--- SELL portfolio coefficients ---\n');
printOLSWithStars(mdlSellOLS);

fprintf('Notes: * p<0.10  ** p<0.05  *** p<0.01\n');

%% 18) PANEL REGRESSION WITH CROSS-SECTION FIXED EFFECTS
fprintf('\n=== PANEL REGRESSIONS WITH FIXED EFFECTS ===\n');

for p = 1:numel(cats)
    portName = cats{p};

    switch portName
        case "buy"
            ruleIdx = find(ruleClass == "buy");
            portRet = Daily.BuyRet;
        case "hold"
            ruleIdx = find(ruleClass == "hold");
            portRet = Daily.HoldRet;
        case "sell"
            ruleIdx = find(ruleClass == "sell");
            portRet = Daily.SellRet;
    end

    nRules_p = numel(ruleIdx);
    nDays    = height(Daily);

    if nRules_p == 0
        fprintf('\nNo rules for %s portfolio, skipping.\n', portName);
        continue
    end

    PanelRet  = [];
    PanelXpos = [];
    PanelXneg = [];
    PanelMRKT = [];
    PanelNWK  = [];
    PanelID   = [];

    for jj = 1:nRules_p
        rIdx    = ruleIdx(jj);
        varName = matlab.lang.makeValidName(ruleNames(rIdx));

        if ~ismember(varName, Daily.Properties.VariableNames)
            continue
        end

        nVec = Daily.(varName);

        prev5 = NaN(nDays,1);
        for i = (w+1):nDays
            prev5(i) = mean(nVec(i-w:i-1), 'omitnan');
        end

        dn = nVec - prev5;

        x = NaN(nDays,1);
        idxValid = prev5 ~= 0 & ~isnan(prev5);
        x(idxValid) = dn(idxValid) ./ prev5(idxValid);

        xpos = zeros(nDays,1);
        xneg = zeros(nDays,1);

        idxPos = ~isnan(x) & x > 0;
        idxNeg = ~isnan(x) & x < 0;

        xpos(idxPos) = x(idxPos);
        xneg(idxNeg) = x(idxNeg);

        PanelRet  = [PanelRet;  portRet];
        PanelXpos = [PanelXpos; xpos];
        PanelXneg = [PanelXneg; xneg];
        PanelMRKT = [PanelMRKT; Daily.MRKT];
        PanelNWK  = [PanelNWK;  Daily.NWK];
        PanelID   = [PanelID;   repmat(jj, nDays, 1)];
    end

    if isempty(PanelID)
        fprintf('\nPanel vuoto per %s portfolio, skipping.\n', portName);
        continue
    end

    nUnits = max(PanelID);
    FE = dummyvar(PanelID);
    FE = FE(:,1:end-1);

    valid = ~isnan(PanelRet)  & ...
            ~isnan(PanelXpos) & ...
            ~isnan(PanelXneg) & ...
            ~isnan(PanelMRKT) & ...
            ~isnan(PanelNWK);

    Y = PanelRet(valid);
    X = [ones(sum(valid),1), ...
         PanelXpos(valid), ...
         PanelXneg(valid), ...
         PanelMRKT(valid), ...
         PanelNWK(valid), ...
         FE(valid,:)];

    [b, ~, ~, ~, stats] = regress(Y, X);

    n_obs  = sum(valid);
    k_tot  = size(X,2);
    df_res = n_obs - k_tot;

    Yhat   = X * b;
    resid  = Y - Yhat;
    s2     = sum(resid.^2) / df_res;
    XtXinv = inv(X' * X);
    se_all = sqrt(s2 * diag(XtXinv));

    tstat_all = b ./ se_all;
    pval_all  = 2 * (1 - tcdf(abs(tstat_all), df_res));

    b_main     = b(1:5);
    se_main    = se_all(1:5);
    tstat_main = tstat_all(1:5);
    pval_main  = pval_all(1:5);

    R2     = stats(1);
    F_stat = stats(2);
    p_F    = stats(3);

    fprintf('\n--- Panel OLS Fixed Effects: %s portfolio ---\n', upper(portName));
    fprintf('Observations: %d  |  Units (rules): %d  |  df residual: %d\n', ...
        n_obs, nUnits, df_res);
    fprintf('R2: %.4f  |  F-stat: %.4f  |  p(F): %.4f\n', R2, F_stat, p_F);
    fprintf('\n%-12s %10s %10s %10s %10s\n', ...
        'Variable','Coeff','Std Err','t-stat','p-value');
    fprintf('%s\n', repmat('-',1,54));

    varLabels = {'Intercept','Xpos','Xneg','MRKT','NWK'};
    for v = 1:5
        sig = '';
        if     pval_main(v) < 0.01, sig = '***';
        elseif pval_main(v) < 0.05, sig = '**';
        elseif pval_main(v) < 0.10, sig = '*';
        end

        fprintf('%-12s %10.4f %10.4f %10.4f %10.4f %s\n', ...
            varLabels{v}, b_main(v), se_main(v), ...
            tstat_main(v), pval_main(v), sig);
    end
    fprintf('Notes: * p<0.10  ** p<0.05  *** p<0.01\n');
end

%% 19) PLOT
if wannaplot == 1
figure('Name','Paper-like TTT portfolios','Position',[100 100 1200 700]);

subplot(2,1,1)
plot(Daily.Date, Daily.BuyPort_n,  'LineWidth', 1.2); hold on;
plot(Daily.Date, Daily.HoldPort_n, 'LineWidth', 1.2);
plot(Daily.Date, Daily.SellPort_n, 'LineWidth', 1.2);
grid on;
title('Daily term-frequency portfolios');
legend('Buy portfolio','Hold portfolio','Sell portfolio','Location','best');
xlabel('Date'); ylabel('n(t)');

subplot(2,1,2)
subplot(2,1,2)
plot(Daily.Date, Daily.CumBuyPort,    'LineWidth', 1.5); hold on;
plot(Daily.Date, Daily.CumHoldPort,   'LineWidth', 1.5);
plot(Daily.Date, Daily.CumSellPort,   'LineWidth', 1.5);
plot(Daily.Date, Daily.CumBH,         'LineWidth', 1.5);
plot(Daily.Date, Daily.CumRandomMean, 'LineWidth', 1.5);
plot(Daily.Date, Daily.CumDJ,         'LineWidth', 1.5);
grid on;
title('Cumulative performance of portfolios');
legend('Buy portfolio','Hold portfolio','Sell portfolio','Buy & Hold','Random mean', 'Dow Jones','Location','best');
xlabel('Date'); ylabel('Growth of 1 unit');
end











function Rules = extractBinaryTermRules(treeMdl, selectedTerms)
% Estrae le regole dall'albero binario di MATLAB.
% Per feature binarie:
%   ramo sinistro  -> termine assente
%   ramo destro    -> termine presente
% Manteniamo solo i termini presenti nella regola.

Rules = struct('classLabel', {}, 'posTerms', {});
cp = treeMdl.CutPredictor;
ch = treeMdl.Children;
nodeClass = treeMdl.NodeClass;

Rules = walkNode(1, strings(0,1), Rules);

    function Rules = walkNode(node, posTerms, Rules)
        leftChild = ch(node,1);
        rightChild = ch(node,2);

        isLeaf = (leftChild == 0 && rightChild == 0);

        if isLeaf
            Rules(end+1).classLabel = string(nodeClass{node});
            Rules(end).posTerms = cellstr(posTerms(:)');
            return
        end

        predictor = string(cp{node});

        if predictor == ""
            if leftChild > 0
                Rules = walkNode(leftChild, posTerms, Rules);
            end
            if rightChild > 0
                Rules = walkNode(rightChild, posTerms, Rules);
            end
            return
        end

        idx = sscanf(char(predictor), 'x%d');
        if isempty(idx) || idx < 1 || idx > numel(selectedTerms)
            if leftChild > 0
                Rules = walkNode(leftChild, posTerms, Rules);
            end
            if rightChild > 0
                Rules = walkNode(rightChild, posTerms, Rules);
            end
            return
        end

        termName = string(selectedTerms(idx));

        % ramo sinistro: termine assente -> non lo aggiungo
        if leftChild > 0
            Rules = walkNode(leftChild, posTerms, Rules);
        end

        % ramo destro: termine presente -> lo aggiungo alla regola
        if rightChild > 0
            Rules = walkNode(rightChild, [posTerms; termName], Rules);
        end
    end
end



%per aggiungiere le *** al p-value
function sig = getSigStars(p)
    sig = '';
    if     p < 0.01
        sig = '***';
    elseif p < 0.05
        sig = '**';
    elseif p < 0.10
        sig = '*';
    end
end

function printOLSWithStars(mdl)
    C = mdl.Coefficients;

    fprintf('\n%-12s %10s %10s %10s %10s\n', ...
        'Variable','Coeff','Std Err','t-stat','p-value');
    fprintf('%s\n', repmat('-',1,54));

    for i = 1:height(C)
        sig = getSigStars(C.pValue(i));
        fprintf('%-12s %10.4f %10.4f %10.4f %10.4f %s\n', ...
            string(C.Properties.RowNames{i}), ...
            C.Estimate(i), ...
            C.SE(i), ...
            C.tStat(i), ...
            C.pValue(i), ...
            sig);
    end
end