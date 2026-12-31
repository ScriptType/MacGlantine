// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "core/hle/service/cmif_types.h"
#include "core/hle/service/service.h"

namespace Service::AM {

/// nn::grcsrv::IMovieWriter: encodes frames of the title into a movie of the album.
/// Movies cannot be written yet: the interface opens, and starting a movie fails.
class IGrcMovieWriter final : public ServiceFramework<IGrcMovieWriter> {
public:
    explicit IGrcMovieWriter(Core::System& system_);
    ~IGrcMovieWriter() override;

private:
    Result Initialize();
    Result Abort();
    Result CheckError();
    Result Start();
};

/// nn::am::service::IMovieWriter: holds the work memory of a title and hands out the writer.
class IMovieWriter final : public ServiceFramework<IMovieWriter> {
public:
    explicit IMovieWriter(Core::System& system_);
    ~IMovieWriter() override;

private:
    Result GetGrcMovieWriter(Out<SharedPointer<IGrcMovieWriter>> out_movie_writer);
};

} // namespace Service::AM
