function [T] = getYahoo_2(symbol, fromDate, toDate)
% getYahoo - Scarica prezzi da Yahoo Finance direttamente in MATLAB
%            senza dipendenze da R o file esterni.

    % Converti le date in Unix timestamp
    t1 = posixtime(datetime(fromDate, 'InputFormat', 'yyyy-MM-dd', 'TimeZone', 'UTC'));
    t2 = posixtime(datetime(toDate,   'InputFormat', 'yyyy-MM-dd', 'TimeZone', 'UTC'));

    % Costruisci l'URL di Yahoo Finance
    url = sprintf(['https://query1.finance.yahoo.com/v8/finance/chart/%s' ...
                   '?interval=1d&period1=%d&period2=%d'], ...
                   symbol, int64(t1), int64(t2));

    % Imposta le opzioni HTTP (Yahoo richiede un User-Agent)
    options = weboptions( ...
        'UserAgent',     'Mozilla/5.0', ...
        'Timeout',       30, ...
        'ContentType',   'json');

    % Scarica e decodifica il JSON
    try
        raw = webread(url, options);
    catch ME
        error('Errore nel download da Yahoo Finance: %s', ME.message);
    end

    % Naviga nella struttura JSON restituita da Yahoo
    result = raw.chart.result;
    if isempty(result)
        T = table();
        warning('Nessun dato restituito da Yahoo per %s.', symbol);
        return;
    end

    % Estrai timestamps e prezzi
    timestamps = result.timestamp;                        % Unix time
    adjclose   = result.indicators.adjclose.adjclose;
    opens      = result.indicators.quote.open;
    highs      = result.indicators.quote.high;
    lows       = result.indicators.quote.low;
    closes     = result.indicators.quote.close;
    volumes    = result.indicators.quote.volume;

    % Converti timestamps in datetime
    dates = datetime(timestamps, 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC');
    dates.TimeZone = '';   % rimuovi timezone per semplicità

    % Costruisci la tabella
    T = table(dates(:), opens(:), highs(:), lows(:), closes(:), ...
              adjclose(:), volumes(:), ...
              'VariableNames', {'Date','Open','High','Low','Close','AdjClose','Volume'});

    % Rimuovi eventuali righe con NaN (mercato chiuso, festività, ecc.)
    T = rmmissing(T);
end