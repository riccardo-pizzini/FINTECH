function News = getMassiveNews(ticker, fromDate, toDate, n_news, apiKey)

baseUrl = "https://api.massive.com/v2/reference/news";
url = baseUrl + ...
    "?ticker=" + ticker + ...
    "&published_utc.gte=" + fromDate + ...
    "&published_utc.lte=" + toDate + ...
    "&limit=" + n_news +...
    "&sort=published_utc" + ...
    "&order=desc" + ...
    "&apiKey=" + apiKey;

opts = weboptions("Timeout",30,"ContentType","json");
data = webread(url, opts);

if ~isfield(data,"results") || isempty(data.results)
    News = table();
    return
end

results = data.results;
n = numel(results);

%inizializzazione vettori
published = strings(n,1);
publisher = strings(n,1);
title = strings(n,1);
description = strings(n,1);

%ciclo sulle news
for i = 1:n
    
    if iscell(results)
        r = results{i}; %cell
    else
        r = results(i); %array
    end

    if isstruct(r) %controllo se r è effettivamnete una struttura
        if isfield(r,"published_utc") && ~isempty(r.published_utc)
            published(i) = string(r.published_utc);
        end

        if isfield(r,"title") && ~isempty(r.title)
            title(i) = string(r.title);
        end

        if isfield(r,"description") && ~isempty(r.description)
            description(i) = string(r.description);
        end

        if isfield(r,"publisher") && isstruct(r.publisher)
            if isfield(r.publisher,"name") && ~isempty(r.publisher.name)
                publisher(i) = string(r.publisher.name);
            end
        end
    end
end

News = table(published, publisher, title, description);
end