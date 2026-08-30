function plotoutput(filename)
    A=load(filename);
    subplot(2,1,1)
    plot(A(:,1), A(:,2))
    grid on
    subplot(2,1,2)
    plot(A(:,1), A(:,3))
    grid on
endfunction