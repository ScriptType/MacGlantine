// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "core/hle/service/am/service/movie_writer.h"
#include "core/hle/service/cmif_serialization.h"

namespace Service::AM {

IGrcMovieWriter::IGrcMovieWriter(Core::System& system_)
    : ServiceFramework{system_, "nn::grcsrv::IMovieWriter"} {
    // Names after the nn::grc functions that send the commands.
    // clang-format off
    static const FunctionInfo functions[] = {
        {0, D<&IGrcMovieWriter::Initialize>, "Initialize (guessed)"},
        {10, D<&IGrcMovieWriter::Abort>, "Abort"},
        {20, D<&IGrcMovieWriter::CheckError>, "CheckError"},
        {100, D<&IGrcMovieWriter::Start>, "Start"},
        {110, nullptr, "WriteMp4Data"},
        {120, nullptr, "RequestFinish"},
        {130, nullptr, "CompleteFinish"},
    };
    // clang-format on

    RegisterHandlers(functions);
}

IGrcMovieWriter::~IGrcMovieWriter() = default;

Result IGrcMovieWriter::Initialize() {
    LOG_WARNING(Service_AM, "(STUBBED) called");
    R_SUCCEED();
}

Result IGrcMovieWriter::Abort() {
    LOG_DEBUG(Service_AM, "called");
    R_SUCCEED();
}

Result IGrcMovieWriter::CheckError() {
    LOG_DEBUG(Service_AM, "called");
    R_SUCCEED();
}

Result IGrcMovieWriter::Start() {
    LOG_WARNING(Service_AM, "Movies cannot be written, returning an error");
    R_THROW(ResultUnknown);
}

IMovieWriter::IMovieWriter(Core::System& system_)
    : ServiceFramework{system_, "nn::am::service::IMovieWriter"} {
    // clang-format off
    static const FunctionInfo functions[] = {
        {0, D<&IMovieWriter::GetGrcMovieWriter>, "GetGrcMovieWriter (guessed)"},
    };
    // clang-format on

    RegisterHandlers(functions);
}

IMovieWriter::~IMovieWriter() = default;

Result IMovieWriter::GetGrcMovieWriter(Out<SharedPointer<IGrcMovieWriter>> out_movie_writer) {
    LOG_DEBUG(Service_AM, "called");
    *out_movie_writer = std::make_shared<IGrcMovieWriter>(system);
    R_SUCCEED();
}

} // namespace Service::AM
