function plotoutput(filename, refresh_seconds)
    if nargin < 1
        filename = 'out/output.txt';
    endif

    % Set refresh_seconds to zero to plot once without watching.
    if nargin < 2
        refresh_seconds = 5;
    endif
    if !isscalar(refresh_seconds) || !isreal(refresh_seconds) ...
            || !isfinite(refresh_seconds) || refresh_seconds < 0
        error('refresh_seconds must be a finite nonnegative scalar');
    endif

    previous_contents = '';
    fig = [];
    input_line = [];
    output_line = [];
    if refresh_seconds > 0
        fprintf('Watching %s every %g seconds. Press Ctrl+C to stop.\n', ...
                filename, refresh_seconds);
    endif

    while true
        if exist(filename, 'file') == 2
            % Read once so the change check and plot use the same snapshot.
            fid = fopen(filename, 'r');
            if fid >= 0
                contents = fread(fid, Inf, '*char')';
                fclose(fid);

                if !strcmp(contents, previous_contents)
                    % Ignore a trailing unfinished row while the solver writes.
                    row_ends = find(contents == char(10));
                    A = zeros(numel(row_ends), 3);
                    count = 0;
                    row_start = 1;
                    for row_end = row_ends
                        values = sscanf(contents(row_start:row_end), ...
                                        '%f , %f , %f , %f');
                        if numel(values) >= 3
                            count += 1;
                            A(count, :) = values(1:3)';
                        endif
                        row_start = row_end + 1;
                    endfor
                    A = A(1:count, :);

                    if !isempty(A)
                        if isempty(fig)
                            fig = figure();
                            ax_input = subplot(2, 1, 1, 'parent', fig);
                            input_line = plot(ax_input, A(:, 1), A(:, 2));
                            grid(ax_input, 'on');
                            xlabel(ax_input, 'Time (s)');
                            ylabel(ax_input, 'Input voltage (V)');
                            ax_output = subplot(2, 1, 2, 'parent', fig);
                            output_line = plot(ax_output, A(:, 1), A(:, 3));
                            grid(ax_output, 'on');
                            xlabel(ax_output, 'Time (s)');
                            ylabel(ax_output, 'Output voltage (V)');
                        else
                            % Reuse graphics objects instead of rebuilding them.
                            set(input_line, 'xdata', A(:, 1), 'ydata', A(:, 2));
                            set(output_line, 'xdata', A(:, 1), 'ydata', A(:, 3));
                        endif
                        drawnow;
                    endif
                    previous_contents = contents;
                endif
            endif
        endif
        if refresh_seconds == 0
            break;
        endif
        if !isempty(fig) && !ishandle(fig)
            break;
        endif
        pause(refresh_seconds);
        % Closing the figure stops the watcher instead of reopening it.
        if !isempty(fig) && !ishandle(fig)
            break;
        endif
    endwhile
endfunction
