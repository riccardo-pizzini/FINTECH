function ig = computeInformationGain(X, Y)
% X: matrice binaria n x p (0/1)
% Y: vettore classi categoriche o stringhe

    if ~iscategorical(Y)
        Y = categorical(Y);
    end

    [n, p] = size(X);
    classes = categories(Y); %categorizza buy/sell/hold -> le rende etichette, non parole
    nc = numel(classes); %somma le categorie -> max 3

    % Entropia della classe H(Y)
    py = zeros(nc,1);
    for c = 1:nc
        py(c) = mean(Y == classes{c}); %media di quante parole ci sono per quella classe sul totale
    end
    HY = -sum(py(py>0) .* log2(py(py>0))); % entropia
    % se le news sono della stessa classe -> entropia bassa

    ig = zeros(p,1);

    for j = 1:p
        xj = X(:,j) > 0; % elenco di posizioni dove la parola al numero "j" è presente(1)

        px1 = mean(xj); %probabilità che la parola sia presente -> xj/X
        px0 = 1 - px1; %probabilità che la parola sia assente

        HY_given_X = 0;

        % caso X=1
        if px1 > 0
            py_x1 = zeros(nc,1);
            for c = 1:nc
                py_x1(c) = mean(Y(xj) == classes{c}); %Y(xj) -> prende da Y solo gli elementi nelle posizioni dove xj è vero
           %Y(xj) seleziona le classi dei documenti dove la parola è presente (può essere buy/sell/hold),
           %facendo == classes{c} andiamo a selezionare solo una classe (es. hold)
            end
            H1 = -sum(py_x1(py_x1>0) .* log2(py_x1(py_x1>0)));
            HY_given_X = HY_given_X + px1 * H1; %entropia di (Y|X)
        end

        % caso X=0
        if px0 > 0
            py_x0 = zeros(nc,1);
            for c = 1:nc
                py_x0(c) = mean(Y(~xj) == classes{c}); %Y(~xj) -> prende da Y solo gli elementi nelle posizioni dove xj è falso
            end
            H0 = -sum(py_x0(py_x0>0) .* log2(py_x0(py_x0>0)));
            HY_given_X = HY_given_X + px0 * H0;
        end

        ig(j) = HY - HY_given_X; %H(Y)-H(Y|X)
    end
end