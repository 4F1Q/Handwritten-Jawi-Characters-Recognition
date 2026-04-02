clc
clear
close all

%% =========================
% PARAMETERS
%% =========================
inputRoot  = 'C:\Users\AFIQ\Documents\intake degree\Machine Vision\Case Study';
outputRoot = 'C:\Users\AFIQ\Documents\intake degree\Machine Vision\Case Study\dataset_processed_HOG';

finalSize = [64 64];

minNoiseArea = 6;
padCrop = 8;
expandX = 0.60;
expandY = 1.50;

showFigures = false;   % MUST be false for batch

if ~exist(outputRoot,'dir')
    mkdir(outputRoot);
end

%% =========================
% READ LETTER FOLDERS
%% =========================
letterDirs = dir(inputRoot);
letterDirs = letterDirs([letterDirs.isdir]);
letterDirs = letterDirs(~ismember({letterDirs.name},{'.','..'}));

fprintf('Found %d letter classes\n', numel(letterDirs));

%% =========================
% LOOP THROUGH EACH LETTER
%% =========================
for i = 1:numel(letterDirs)

    letterName = letterDirs(i).name;
    inputFolder  = fullfile(inputRoot, letterName);
    outputFolder = fullfile(outputRoot, letterName);

    if ~exist(outputFolder,'dir')
        mkdir(outputFolder);
    end

    imageFiles = dir(fullfile(inputFolder, '*.jpg'));

    fprintf('Processing [%s] : %d images\n', letterName, numel(imageFiles));

    %% =========================
    % LOOP THROUGH EACH IMAGE
    %% =========================
    for k = 1:numel(imageFiles)

        imgName = imageFiles(k).name;
        imgPath = fullfile(inputFolder, imgName);

        try
            %% ===== READ IMAGE =====
            img = imread(imgPath);

            %% ===== GRAYSCALE =====
            if size(img,3) == 3
                gray = rgb2gray(img);
            else
                gray = img;
            end

            %% ===== FILTER + CONTRAST =====
            grayF = medfilt2(gray,[3 3]);
            grayE = imadjust(grayF, stretchlim(grayF,[0.01 0.99]), [0 1]);

            %% ===== BINARIZATION (ROI ONLY) =====
            BW = imbinarize(grayE, graythresh(grayE));
            BW = ~BW;
            BWclean = bwareaopen(BW, minNoiseArea);

            %% ===== CONNECTED COMPONENTS =====
            CC = bwconncomp(BWclean);
            stats = regionprops(CC,'Area','BoundingBox','Centroid');

            if isempty(stats)
                warning('Skipped %s (no foreground)', imgName);
                continue;
            end

            %% ===== MAIN BODY =====
            [~,idxMain] = max([stats.Area]);
            bbMain = stats(idxMain).BoundingBox;

            padX = expandX * bbMain(3);
            padY = expandY * bbMain(4);

            xMin = bbMain(1) - padX;
            xMax = bbMain(1) + bbMain(3) + padX;
            yMin = bbMain(2) - padY;
            yMax = bbMain(2) + bbMain(4) + padY;

            keep = false(1,CC.NumObjects);
            for j = 1:CC.NumObjects
                c = stats(j).Centroid;
                if c(1)>=xMin && c(1)<=xMax && c(2)>=yMin && c(2)<=yMax
                    keep(j) = true;
                end
            end

            BWkeep = false(size(BWclean));
            for j = find(keep)
                BWkeep(CC.PixelIdxList{j}) = true;
            end

            %% ===== UNION BOUNDING BOX =====
            statsKeep = regionprops(BWkeep,'BoundingBox');
            bbs = vertcat(statsKeep.BoundingBox);

            x1 = min(bbs(:,1)); y1 = min(bbs(:,2));
            x2 = max(bbs(:,1)+bbs(:,3));
            y2 = max(bbs(:,2)+bbs(:,4));

            x = max(floor(x1)-padCrop,1);
            y = max(floor(y1)-padCrop,1);
            w = min(ceil(x2-x1)+2*padCrop, size(grayE,2)-x);
            h = min(ceil(y2-y1)+2*padCrop, size(grayE,1)-y);

            grayROI = imcrop(grayE,[x y w h]);

            %% ===== PAD TO SQUARE =====
            [r,c] = size(grayROI);
            m = max(r,c);
            graySquare = uint8(255*ones(m,m));

            r0 = floor((m-r)/2)+1;
            c0 = floor((m-c)/2)+1;
            graySquare(r0:r0+r-1,c0:c0+c-1) = grayROI;

            %% ===== FINAL RESIZE =====
            grayFinal = imresize(graySquare, finalSize,'bilinear');

            %% ===== SAVE =====
            imwrite(grayFinal, fullfile(outputFolder, imgName));

        catch ME
            warning('Error processing %s : %s', imgName, ME.message);
        end

    end
end

disp('Batch preprocessing completed successfully.');